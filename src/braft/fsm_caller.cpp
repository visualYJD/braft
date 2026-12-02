// Copyright (c) 2015 Baidu.com, Inc. All Rights Reserved
// 
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// 
//     http://www.apache.org/licenses/LICENSE-2.0
// 
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Authors: Zhangyi Chen(chenzhangyi01@baidu.com)
//          Wang,Yao(wangyao02@baidu.com)
//          Xiong,Kai(xiongkai@baidu.com)

#include <butil/logging.h>
#include "braft/raft.h"
#include "braft/log_manager.h"
#include "braft/node.h"
#include "braft/util.h"
#include "braft/raft.pb.h"
#include "braft/log_entry.h"
#include "braft/errno.pb.h"
#include "braft/node.h"

#include "braft/fsm_caller.h"
#include <algorithm>                         // std::min
#include <bthread/unstable.h>
#include <bvar/bvar.h>

DEFINE_bool(raft_enable_commit_trace, true,
            "Stamp the commit->apply path (commit index reached, task enqueued,"
            " batch dequeued, before on_apply) with wall-clock time and expose"
            " the stamps per entry through braft::Iterator");
BRPC_VALIDATE_GFLAG(raft_enable_commit_trace, brpc::PassValidate);

DEFINE_int32(raft_commit_trace_slots, 1024,
             "Slots of the per-node ring that keeps commit-trace stamps until"
             " the state machine applies the entries. Read once per node at"
             " init; 40 bytes each");

namespace braft {

static bvar::CounterRecorder g_commit_tasks_batch_counter(
        "raft_commit_tasks_batch_counter");
// Commit-trace segments, microseconds, process wide. The per-entry view of the
// same stamps is what Iterator hands to the StateMachine.
//   raft_commit_to_enqueue  commit index advanced -> COMMITTED task about to
//                           be queued (see on_committed for why not "queued")
//   raft_fsm_queue_wait     from there -> FSM bthread picked the batch up
//   raft_fsm_fetch          batch picked up -> first on_apply of the batch
static bvar::LatencyRecorder g_commit_to_enqueue_latency("raft_commit_to_enqueue");
static bvar::LatencyRecorder g_fsm_queue_wait_latency("raft_fsm_queue_wait");
static bvar::LatencyRecorder g_fsm_fetch_latency("raft_fsm_fetch");
// Entries applied without a matching trail record: the ring was lapped (the
// state machine fell raft_commit_trace_slots notifications behind), or the
// record was dropped, or tracing was off when it would have been made, or it
// had not been made yet because the thread of an older notification was
// preempted between the BallotBox unlock and record() while a newer one
// queued its task first (tickets are taken in order, records are not). A
// steady non-zero rate here means the segments above under-count.
static bvar::Adder<int64_t> g_commit_trace_miss("raft_commit_trace_miss");
// Records CommitTrail::record() refused to write because the slot was still
// being filled by, or already taken by, another ticket: a writer preempted
// for a whole lap of the ring. Each one is a miss for the entries it covered.
static bvar::Adder<int64_t> g_commit_trace_drop("raft_commit_trace_drop");

DEFINE_int32(raft_fsm_caller_commit_batch, 512, 
             "Max numbers of logs for the state machine to commit in a single batch");
BRPC_VALIDATE_GFLAG(raft_fsm_caller_commit_batch, brpc::PositiveInteger);

// ------------- CommitTrail
CommitTrail::CommitTrail(int32_t size)
    : _slots(size > 0 ? size : 1)
    , _write_count(0)
{
}

bool CommitTrail::record(uint64_t ticket, int64_t first_index,
                         int64_t last_index, int64_t commit_time_ns,
                         int64_t enqueue_time_ns) {
    Slot& slot = _slots[ticket % _slots.size()];
    const uint64_t claimed = 2 * (ticket + 1);
    uint64_t cur = slot.seq.load(butil::memory_order_acquire);
    // Give up rather than write into a slot that another ticket is still
    // filling (even and non-zero) or that a newer ticket already owns (any
    // value at or above our own claim). The first happens when a writer was
    // preempted inside this function for a whole lap of the ring, the second
    // when it was preempted before getting here. Both cost one counted miss;
    // writing anyway could hand the reader a mix of two records.
    if ((cur != 0 && (cur & 1) == 0) || cur >= claimed) {
        return false;
    }
    if (!slot.seq.compare_exchange_strong(cur, claimed,
                                          butil::memory_order_acq_rel,
                                          butil::memory_order_relaxed)) {
        return false;
    }
    // Seqlock writer: the claim must become visible no later than any payload
    // word. The CAS alone orders the claim before the stores in this thread,
    // but a reader that observes a payload word synchronizes only with a
    // release fence in front of that store; with it, the reader's own acquire
    // fence before its second look at seq is guaranteed to show the claim,
    // and the torn record is rejected.
    butil::atomic_thread_fence(butil::memory_order_release);
    slot.first_index.store(first_index, butil::memory_order_relaxed);
    slot.last_index.store(last_index, butil::memory_order_relaxed);
    slot.commit_time_ns.store(commit_time_ns, butil::memory_order_relaxed);
    slot.enqueue_time_ns.store(enqueue_time_ns, butil::memory_order_relaxed);
    slot.seq.store(claimed + 1, butil::memory_order_release);
    return true;
}

int CommitTrail::read_slot(uint64_t n, int64_t* first_index,
                           int64_t* last_index, int64_t* commit_time_ns,
                           int64_t* enqueue_time_ns) const {
    const Slot& slot = _slots[n % _slots.size()];
    const uint64_t want = 2 * (n + 1) + 1;
    const uint64_t seq = slot.seq.load(butil::memory_order_acquire);
    if (seq != want) {
        return seq > want ? -1 : 0;
    }
    *first_index = slot.first_index.load(butil::memory_order_relaxed);
    *last_index = slot.last_index.load(butil::memory_order_relaxed);
    *commit_time_ns = slot.commit_time_ns.load(butil::memory_order_relaxed);
    *enqueue_time_ns = slot.enqueue_time_ns.load(butil::memory_order_relaxed);
    // Seqlock reader, second half: the payload loads must complete before
    // seq is re-read, so that a writer which claimed the slot in between
    // cannot have handed us a mix of two records.
    butil::atomic_thread_fence(butil::memory_order_acquire);
    const uint64_t again = slot.seq.load(butil::memory_order_relaxed);
    if (again != want) {
        return again > want ? -1 : 0;
    }
    return 1;
}

int CommitTrail::lookup(int64_t log_index, uint64_t hint_ticket,
                        Result* out) const {
    *out = Result();
    const uint64_t size = _slots.size();
    const uint64_t end = _write_count.load(butil::memory_order_acquire);
    if (end == 0) {
        return 0;
    }
    // How many slots to look past one that is being filled or was dropped
    // before concluding that what we want is not around here.
    const int kProbe = 8;
    int64_t first = 0;
    int64_t last = 0;
    int64_t tc = 0;
    int64_t te = 0;

    // Fast path for a caller walking consecutive indexes: the record after
    // the one it just used is the next ticket up, or a few further when
    // tickets in between were dropped.
    if (hint_ticket != 0 && hint_ticket < end) {
        const uint64_t stop = std::min(end, hint_ticket + kProbe);
        for (uint64_t n = hint_ticket; n < stop; ++n) {
            const int st = read_slot(n, &first, &last, &tc, &te);
            if (st < 0) {
                break;   // lapped; the full scan sorts it out
            }
            if (st == 0) {
                continue;
            }
            if (first <= log_index && log_index <= last) {
                out->commit_time_ns = tc;
                out->enqueue_time_ns = te;
                out->last_index = last;
                out->ticket = n;
                return 1;
            }
            if (first > log_index) {
                // Ran past it. Tickets are in range order, so the record for
                // log_index could only sit in [hint_ticket, n), and every
                // slot there just read as unpublished or dropped: not there.
                return 0;
            }
        }
    }

    // Evicted? Tickets are in range order, so when the oldest record still
    // readable starts above log_index there is nothing older to find. A few
    // slot reads here save a state machine that fell a whole ring behind
    // from walking the entire ring for every single entry.
    if (end > size) {
        const uint64_t oldest = end - size;
        for (uint64_t n = oldest; n < oldest + kProbe && n < end; ++n) {
            const int st = read_slot(n, &first, &last, &tc, &te);
            if (st <= 0) {
                continue;   // being filled, dropped, or reused since: look up
            }
            if (first > log_index) {
                out->evicted_below = first;
                return -1;
            }
            break;
        }
    }

    // Full scan, newest slot first, stopping at the first record that ends
    // below log_index: nothing older can cover it.
    const uint64_t scan_num = std::min(end, size);
    for (uint64_t k = 0; k < scan_num; ++k) {
        const uint64_t n = end - 1 - k;
        const int st = read_slot(n, &first, &last, &tc, &te);
        if (st < 0) {
            // A newer ticket reused this slot while we walked towards it:
            // lapped, and every older slot has been reused as well.
            break;
        }
        if (st == 0) {
            // Still being filled, or dropped: whatever it holds is not what
            // we want. Older slots are fine.
            continue;
        }
        if (first <= log_index && log_index <= last) {
            out->commit_time_ns = tc;
            out->enqueue_time_ns = te;
            out->last_index = last;
            out->ticket = n;
            return 1;
        }
        if (last < log_index) {
            break;
        }
    }
    return 0;
}

// ------------- FSMCaller
FSMCaller::FSMCaller()
    : _log_manager(NULL)
    , _fsm(NULL)
    , _closure_queue(NULL)
    , _last_applied_index(0)
    , _last_applied_term(0)
    , _after_shutdown(NULL)
    , _node(NULL)
    , _cur_task(IDLE)
    , _applying_index(0)
    , _queue_started(false)
    , _commit_trail(NULL)
{
}

FSMCaller::~FSMCaller() {
    CHECK(_after_shutdown == NULL);
    delete _commit_trail;
    _commit_trail = NULL;
}

int FSMCaller::run(void* meta, bthread::TaskIterator<ApplyTask>& iter) {
    FSMCaller* caller = (FSMCaller*)meta;
    if (iter.is_queue_stopped()) {
        caller->do_shutdown();
        return 0;
    }
    int64_t max_committed_index = -1;
    int64_t counter = 0;
    size_t  batch_size = FLAGS_raft_fsm_caller_commit_batch;
    for (; iter; ++iter) {
        if (iter->type == COMMITTED && counter < batch_size) {
            if (iter->committed_index > max_committed_index) {
                max_committed_index = iter->committed_index;
                counter++;
            }
        } else {
            if (max_committed_index >= 0) {
                caller->_cur_task = COMMITTED;
                caller->do_committed(max_committed_index, counter);
                max_committed_index = -1;
                g_commit_tasks_batch_counter << counter;
                counter = 0;
                batch_size = FLAGS_raft_fsm_caller_commit_batch;
            }
            switch (iter->type) {
            case COMMITTED:
                if (iter->committed_index > max_committed_index) {
                    max_committed_index = iter->committed_index;
                    counter++;
                }
                break;
            case SNAPSHOT_SAVE:
                caller->_cur_task = SNAPSHOT_SAVE;
                if (caller->pass_by_status(iter->done)) {
                    caller->do_snapshot_save((SaveSnapshotClosure*)iter->done);
                }
                break;
            case SNAPSHOT_LOAD:
                caller->_cur_task = SNAPSHOT_LOAD;
                // TODO: do we need to allow the snapshot loading to recover the
                // StateMachine if possible?
                if (caller->pass_by_status(iter->done)) {
                    caller->do_snapshot_load((LoadSnapshotClosure*)iter->done);
                }
                break;
            case LEADER_STOP:
                caller->_cur_task = LEADER_STOP;
                caller->do_leader_stop(*(iter->status));
                delete iter->status;
                break;
            case LEADER_START:
                caller->do_leader_start(*(iter->leader_start_context));
                delete iter->leader_start_context;
                break;
            case START_FOLLOWING:
                caller->_cur_task = START_FOLLOWING;
                caller->do_start_following(*(iter->leader_change_context));
                delete iter->leader_change_context;
                break;
            case STOP_FOLLOWING:
                caller->_cur_task = STOP_FOLLOWING;
                caller->do_stop_following(*(iter->leader_change_context));
                delete iter->leader_change_context;
                break;
            case ERROR:
                caller->_cur_task = ERROR;
                caller->do_on_error((OnErrorClousre*)iter->done);
                break;
            case IDLE:
                CHECK(false) << "Can't reach here";
                break;
            };
        }
    }
    if (max_committed_index >= 0) {
        caller->_cur_task = COMMITTED;
        caller->do_committed(max_committed_index, counter);
        g_commit_tasks_batch_counter << counter;
        counter = 0;
    }
    caller->_cur_task = IDLE;
    return 0;
}

bool FSMCaller::pass_by_status(Closure* done) {
    brpc::ClosureGuard done_guard(done);
    if (!_error.status().ok()) {
        if (done) {
            done->status().set_error(
                        EINVAL, "FSMCaller is in bad status=`%s'",
                                _error.status().error_cstr());
        }
        return false;
    }
    done_guard.release();
    return true;
}

int FSMCaller::init(const FSMCallerOptions &options) {
    if (options.log_manager == NULL || options.fsm == NULL 
            || options.closure_queue == NULL) {
        return EINVAL;
    }
    _log_manager = options.log_manager;
    _fsm = options.fsm;
    _closure_queue = options.closure_queue;
    _after_shutdown = options.after_shutdown;
    _node = options.node;
    _last_applied_index.store(options.bootstrap_id.index,
                              butil::memory_order_relaxed);
    _last_applied_term = options.bootstrap_id.term;
    if (_node) {
        _node->AddRef();
    }
    // Always allocated, even when tracing is off right now: the flag can be
    // turned on later and on_committed must have somewhere to record without
    // taking a lock to check.
    if (_commit_trail == NULL) {
        _commit_trail = new CommitTrail(FLAGS_raft_commit_trace_slots);
    }
    
    bthread::ExecutionQueueOptions execq_opt;
    execq_opt.bthread_attr = options.usercode_in_pthread 
                             ? BTHREAD_ATTR_PTHREAD
                             : BTHREAD_ATTR_NORMAL;
    if (bthread::execution_queue_start(&_queue_id,
                                   &execq_opt,
                                   FSMCaller::run,
                                   this) != 0) {
        LOG(ERROR) << "fsm fail to start execution_queue";
        return -1;
    }
    _queue_started = true;
    return 0;
}

int FSMCaller::shutdown() {
    if (_queue_started) {
        return bthread::execution_queue_stop(_queue_id);
    }
    return 0;
}

void FSMCaller::do_shutdown() {
    if (_node) {
        _node->Release();
        _node = NULL;
    }
    _fsm->on_shutdown();
    if (_after_shutdown) {
        google::protobuf::Closure* saved_done = _after_shutdown;
        _after_shutdown = NULL;
        // after this point, |this| is likely to be destroyed, don't touch
        // anything
        saved_done->Run();
    }
}

uint64_t FSMCaller::reserve_commit_ticket() {
    if (_commit_trail == NULL || !FLAGS_raft_enable_commit_trace) {
        return 0;
    }
    return _commit_trail->reserve() + 1;
}

int FSMCaller::on_committed(int64_t committed_index,
                            int64_t first_committed_index,
                            uint64_t commit_ticket,
                            int64_t commit_time_ns) {
    if (commit_ticket != 0 && commit_time_ns != 0 && _commit_trail != NULL) {
        // Te is taken, and the record made, BEFORE the task is queued: once
        // execution_queue_execute has returned, the FSM bthread may already
        // be looking this range up, and a record landing after that would be
        // a miss for the first entries of the batch. The price is that Te
        // marks "about to be queued" rather than "queued": the execute call
        // itself, sub-microsecond unless it has to start the consumer
        // bthread, is charged to the queue wait, which is the segment large
        // enough to be worth splitting in the first place.
        const int64_t te = commit_trace_now_ns();
        if (te != 0) {   // the flag may have been flipped off in between
            if (_commit_trail->record(commit_ticket - 1, first_committed_index,
                                      committed_index, commit_time_ns, te)) {
                const int64_t us = (te - commit_time_ns) / 1000;
                if (us >= 0) {   // CLOCK_REALTIME can be stepped backwards
                    g_commit_to_enqueue_latency << us;
                }
            } else {
                g_commit_trace_drop << 1;
            }
        }
    }
    ApplyTask t;
    t.type = COMMITTED;
    t.committed_index = committed_index;
    return bthread::execution_queue_execute(_queue_id, t);
}

class OnErrorClousre : public Closure {
public:
    OnErrorClousre(const Error& e) : _e(e) {
    }
    const Error& error() { return _e; }
    void Run() {
        delete this;
    }
private:
    ~OnErrorClousre() {}
    Error _e;
};

int FSMCaller::on_error(const Error& e) {
    OnErrorClousre* c = new OnErrorClousre(e);
    ApplyTask t;
    t.type = ERROR;
    t.done = c;
    if (bthread::execution_queue_execute(_queue_id, t, 
                                         &bthread::TASK_OPTIONS_URGENT) != 0) {
        c->Run();
        return -1;
    }
    return 0;
}

void FSMCaller::do_on_error(OnErrorClousre* done) {
    brpc::ClosureGuard done_guard(done);
    set_error(done->error());
}

void FSMCaller::set_error(const Error& e) {
    if (_error.type() != ERROR_TYPE_NONE) {
        // Error has already reported
        return;
    }
    _error = e;
    if (_fsm) {
        _fsm->on_error(_error);
    }
    if (_node) {
        _node->on_error(_error);
    }
}

void FSMCaller::do_committed(int64_t committed_index, int64_t merged_commits) {
    if (!_error.status().ok()) {
        return;
    }
    // Td: this batch has been picked off the execution queue. Taken first so
    // that the queue wait measured below stops where our own work starts.
    const int64_t td = commit_trace_now_ns();
    int64_t last_applied_index = _last_applied_index.load(
                                        butil::memory_order_relaxed);

    // We can tolerate the disorder of committed_index
    if (last_applied_index >= committed_index) {
        return;
    }
    std::vector<Closure*> closure;
    int64_t first_closure_index = 0;
    CHECK_EQ(0, _closure_queue->pop_closure_until(committed_index, &closure,
                                                  &first_closure_index));

    IteratorImpl iter_impl(_fsm, _log_manager, &closure, first_closure_index,
                 last_applied_index, committed_index, &_applying_index,
                 _commit_trail, td, merged_commits);
    bool first_apply = true;
    for (; iter_impl.is_good();) {
        if (iter_impl.entry()->type != ENTRY_TYPE_DATA) {
            if (iter_impl.entry()->type == ENTRY_TYPE_CONFIGURATION) {
                if (iter_impl.entry()->old_peers == NULL) {
                    // Joint stage is not supposed to be noticeable by end users.
                    _fsm->on_configuration_committed(
                            Configuration(*iter_impl.entry()->peers),
                            iter_impl.entry()->id.index);
                }
            }
            // For other entries, we have nothing to do besides flush the
            // pending tasks and run this closure to notify the caller that the
            // entries before this one were successfully committed and applied.
            if (iter_impl.done()) {
                iter_impl.done()->Run();
            }
            iter_impl.next();
            continue;
        }
        if (td != 0) {
            // Tf: stamped before EVERY on_apply, not only the first one. A
            // batch that contains a non-DATA entry reaches this point twice,
            // and the entries behind that second call really did wait for the
            // first on_apply to finish, so their fetch segment has to include
            // it; only the process-wide bvar keeps the first call's view.
            const int64_t tf = commit_trace_now_ns();
            iter_impl.set_pre_apply_time_ns(tf);
            if (first_apply && tf >= td) {   // tf == 0: flag flipped off
                g_fsm_fetch_latency << (tf - td) / 1000;
            }
        }
        first_apply = false;
        Iterator iter(&iter_impl);
        _fsm->on_apply(iter);
        LOG_IF(ERROR, iter.valid())
                << "Node " << _node->node_id() 
                << " Iterator is still valid, did you return before iterator "
                   " reached the end?";
        // Try move to next in case that we pass the same log twice.
        iter.next();
    }
    if (iter_impl.has_error()) {
        set_error(iter_impl.error());
        iter_impl.run_the_rest_closure_with_error();
    }
    const int64_t last_index = iter_impl.index() - 1;
    const int64_t last_term = _log_manager->get_term(last_index);
    LogId last_applied_id(last_index, last_term);
    _last_applied_index.store(committed_index, butil::memory_order_release);
    _last_applied_term = last_term;
    _log_manager->set_applied_id(last_applied_id);
}

int FSMCaller::on_snapshot_save(SaveSnapshotClosure* done) {
    ApplyTask task;
    task.type = SNAPSHOT_SAVE;
    task.done = done;
    return bthread::execution_queue_execute(_queue_id, task);
}

void FSMCaller::do_snapshot_save(SaveSnapshotClosure* done) {
    CHECK(done);

    int64_t last_applied_index = _last_applied_index.load(butil::memory_order_relaxed);

    SnapshotMeta meta;
    meta.set_last_included_index(last_applied_index);
    meta.set_last_included_term(_last_applied_term);
    ConfigurationEntry conf_entry;
    _log_manager->get_configuration(last_applied_index, &conf_entry);
    for (Configuration::const_iterator
            iter = conf_entry.conf.begin();
            iter != conf_entry.conf.end(); ++iter) { 
        *meta.add_peers() = iter->to_string();
    }
    for (Configuration::const_iterator
            iter = conf_entry.old_conf.begin();
            iter != conf_entry.old_conf.end(); ++iter) { 
        *meta.add_old_peers() = iter->to_string();
    }

    SnapshotWriter* writer = done->start(meta);
    if (!writer) {
        done->status().set_error(EINVAL, "snapshot_storage create SnapshotWriter failed");
        done->Run();
        return;
    }

    _fsm->on_snapshot_save(writer, done);
    return;
}

int FSMCaller::on_snapshot_load(LoadSnapshotClosure* done) {
    ApplyTask task;
    task.type = SNAPSHOT_LOAD;
    task.done = done;
    return bthread::execution_queue_execute(_queue_id, task);
}

void FSMCaller::do_snapshot_load(LoadSnapshotClosure* done) {
    //TODO done_guard
    SnapshotReader* reader = done->start();
    if (!reader) {
        done->status().set_error(EINVAL, "open SnapshotReader failed");
        done->Run();
        return;
    }

    SnapshotMeta meta;
    int ret = reader->load_meta(&meta);
    if (0 != ret) {
        done->status().set_error(ret, "SnapshotReader load_meta failed.");
        done->Run();
        if (ret == EIO) {
            Error e;
            e.set_type(ERROR_TYPE_SNAPSHOT);
            e.status().set_error(ret, "Fail to load snapshot meta");
            set_error(e);
        }
        return;
    }

    LogId last_applied_id;
    last_applied_id.index = _last_applied_index.load(butil::memory_order_relaxed);
    last_applied_id.term = _last_applied_term;
    LogId snapshot_id;
    snapshot_id.index = meta.last_included_index();
    snapshot_id.term = meta.last_included_term();
    if (last_applied_id > snapshot_id) {
        done->status().set_error(ESTALE,"Loading a stale snapshot"
                                 " last_applied_index=%" PRId64 " last_applied_term=%" PRId64
                                 " snapshot_index=%" PRId64 " snapshot_term=%" PRId64,
                                 last_applied_id.index, last_applied_id.term,
                                 snapshot_id.index, snapshot_id.term);
        return done->Run();
    }

    ret = _fsm->on_snapshot_load(reader);
    if (ret != 0) {
        done->status().set_error(ret, "StateMachine on_snapshot_load failed");
        done->Run();
        Error e;
        e.set_type(ERROR_TYPE_STATE_MACHINE);
        e.status().set_error(ret, "StateMachine on_snapshot_load failed");
        set_error(e);
        return;
    }

    if (meta.old_peers_size() == 0) {
        // Joint stage is not supposed to be noticeable by end users.
        Configuration conf;
        for (int i = 0; i < meta.peers_size(); ++i) {
            conf.add_peer(meta.peers(i));
        }
        _fsm->on_configuration_committed(conf, meta.last_included_index());
    }

    _last_applied_index.store(meta.last_included_index(),
                              butil::memory_order_release);
    _last_applied_term = meta.last_included_term();
    done->Run();
}

int FSMCaller::on_leader_stop(const butil::Status& status) {
    ApplyTask task;
    task.type = LEADER_STOP;
    butil::Status* on_leader_stop_status = new butil::Status(status);
    task.status = on_leader_stop_status;
    if (bthread::execution_queue_execute(_queue_id, task) != 0) {
        delete on_leader_stop_status;
        return -1;
    }
    return 0;
}

int FSMCaller::on_leader_start(int64_t term, int64_t lease_epoch) {
    ApplyTask task;
    task.type = LEADER_START;
    LeaderStartContext* on_leader_start_context =
        new LeaderStartContext(term, lease_epoch);
    task.leader_start_context = on_leader_start_context;
    if (bthread::execution_queue_execute(_queue_id, task) != 0) {
        delete on_leader_start_context;
        return -1;
    }
    return 0;
}

void FSMCaller::do_leader_stop(const butil::Status& status) {
    _fsm->on_leader_stop(status);
}

void FSMCaller::do_leader_start(const LeaderStartContext& leader_start_context) {
    _node->leader_lease_start(leader_start_context.lease_epoch);
    _fsm->on_leader_start(leader_start_context.term);
}

int FSMCaller::on_start_following(const LeaderChangeContext& start_following_context) {
    ApplyTask task;
    task.type = START_FOLLOWING;
    LeaderChangeContext* context  = new LeaderChangeContext(start_following_context.leader_id(), 
            start_following_context.term(), start_following_context.status());
    task.leader_change_context = context;
    if (bthread::execution_queue_execute(_queue_id, task) != 0) {
        delete context;
        return -1;
    }
    return 0;
}

int FSMCaller::on_stop_following(const LeaderChangeContext& stop_following_context) {
    ApplyTask task;
    task.type = STOP_FOLLOWING;
    LeaderChangeContext* context = new LeaderChangeContext(stop_following_context.leader_id(), 
            stop_following_context.term(), stop_following_context.status());
    task.leader_change_context = context;
    if (bthread::execution_queue_execute(_queue_id, task) != 0) {
        delete context;
        return -1;
    }
    return 0;
}

void FSMCaller::do_start_following(const LeaderChangeContext& start_following_context) {
    _fsm->on_start_following(start_following_context);
}

void FSMCaller::do_stop_following(const LeaderChangeContext& stop_following_context) {
    _fsm->on_stop_following(stop_following_context);
}

void FSMCaller::describe(std::ostream &os, bool use_html) {
    const char* newline = (use_html) ? "<br>" : "\n";
    TaskType cur_task = _cur_task;
    const int64_t applying_index = _applying_index.load(
                                    butil::memory_order_relaxed);
    os << "state_machine: ";
    switch (cur_task) {
    case IDLE:
        os << "Idle";
        break;
    case COMMITTED:
        os << "Applying log_index=" << applying_index;
        break;
    case SNAPSHOT_SAVE:
        os << "Saving snapshot";
        break;
    case SNAPSHOT_LOAD:
        os << "Loading snapshot";
        break;
    case ERROR:
        os << "Notifying error";
        break;
    case LEADER_STOP:
        os << "Notifying leader stop";
        break;
    case LEADER_START:
        os << "Notifying leader start";
        break;
    case START_FOLLOWING:
        os << "Notifying start following";
        break;
    case STOP_FOLLOWING:
        os << "Notifying stop following";
        break;
    }
    os << newline;
}

int64_t FSMCaller::applying_index() const {
    TaskType cur_task = _cur_task;
    if (cur_task != COMMITTED) {
        return 0;
    } else {
        return _applying_index.load(butil::memory_order_relaxed);
    }
}

void FSMCaller::join() {
    if (_queue_started) {
        bthread::execution_queue_join(_queue_id);
        _queue_started = false;
    }
}

IteratorImpl::IteratorImpl(StateMachine* sm, LogManager* lm,
                          std::vector<Closure*> *closure, 
                          int64_t first_closure_index,
                          int64_t last_applied_index, 
                          int64_t committed_index,
                          butil::atomic<int64_t>* applying_index,
                          const CommitTrail* trail,
                          int64_t dequeue_time_ns,
                          int64_t merged_commits)
        : _sm(sm)
        , _lm(lm)
        , _closure(closure)
        , _first_closure_index(first_closure_index)
        , _cur_index(last_applied_index)
        , _committed_index(committed_index)
        , _cur_entry(NULL)
        , _applying_index(applying_index)
        , _trail(trail)
        , _batch_first_index(last_applied_index + 1)
        , _merged_commits(merged_commits)
        , _dequeue_time_ns(dequeue_time_ns)
        , _pre_apply_time_ns(0)
        , _commit_time_ns(0)
        , _enqueue_time_ns(0)
        , _trail_last_index(0)
        , _trail_hint(0)
        , _trail_evicted_below(0)
        , _queue_wait_sampled(false)
{ next(); }

void IteratorImpl::load_commit_stamps() {
    if (_trail == NULL || _dequeue_time_ns == 0) {
        _commit_time_ns = 0;
        _enqueue_time_ns = 0;
        return;
    }
    // One trail record usually covers several consecutive entries (the
    // BallotBox commits a whole AppendEntries range at once), so the record
    // found for the previous entry is reused while _cur_index is still inside
    // it, and once it runs out the search starts right after that record's
    // ticket. Without both a lagging state machine would rescan up to the
    // whole ring for each of up to raft_fsm_caller_commit_batch entries.
    if (_cur_index <= _trail_last_index) {
        return;
    }
    _commit_time_ns = 0;
    _enqueue_time_ns = 0;
    _trail_last_index = 0;
    if (_cur_index < _trail_evicted_below) {
        // A lookup already found the ring starting above this index, and a
        // record that lands from now on can only be newer still.
        g_commit_trace_miss << 1;
        return;
    }
    CommitTrail::Result r;
    const int st = _trail->lookup(_cur_index, _trail_hint, &r);
    if (st > 0) {
        _commit_time_ns = r.commit_time_ns;
        _enqueue_time_ns = r.enqueue_time_ns;
        _trail_last_index = r.last_index;
        _trail_hint = r.ticket + 1;
        if (!_queue_wait_sampled) {
            // The earliest enqueue stamp this batch still has a record for,
            // so Td minus it is how long the batch's first surviving
            // notification sat in the queue. Not fed when it reads negative:
            // a record that landed late (its notifier was preempted while a
            // newer one queued the task this batch was dequeued for), or a
            // stepped CLOCK_REALTIME.
            _queue_wait_sampled = true;
            if (_enqueue_time_ns <= _dequeue_time_ns) {
                g_fsm_queue_wait_latency
                        << (_dequeue_time_ns - _enqueue_time_ns) / 1000;
            }
        }
        return;
    }
    if (st < 0) {
        _trail_evicted_below = r.evicted_below;
    }
    // The hint is kept on a plain miss: a record that has simply not landed
    // yet (its notifier preempted after the BallotBox unlock, see the
    // CommitTrail class comment) will show up where the hint points.
    g_commit_trace_miss << 1;
}

void IteratorImpl::next() {
    if (_cur_entry) {
        _cur_entry->Release();
        _cur_entry = NULL;
    }
    if (_cur_index <= _committed_index) {
        ++_cur_index;
        if (_cur_index <= _committed_index) {
            _cur_entry = _lm->get_entry(_cur_index);
            if (_cur_entry == NULL) {
                _error.set_type(ERROR_TYPE_LOG);
                _error.status().set_error(-1,
                        "Fail to get entry at index=%" PRId64
                        " while committed_index=%" PRId64,
                        _cur_index, _committed_index);
            }
            _applying_index->store(_cur_index, butil::memory_order_relaxed);
            load_commit_stamps();
        }
    }
}

Closure* IteratorImpl::done() const {
    if (_cur_index < _first_closure_index) {
        return NULL;
    }
    return (*_closure)[_cur_index - _first_closure_index];
}

void IteratorImpl::set_error_and_rollback(
            size_t ntail, const butil::Status* st) {
    if (ntail == 0) {
        CHECK(false) << "Invalid ntail=" << ntail;
        return;
    }
    if (_cur_entry == NULL || _cur_entry->type != ENTRY_TYPE_DATA) {
        _cur_index -= ntail;
    } else {
        _cur_index -= (ntail - 1);
    }
    if (_cur_entry) {
        _cur_entry->Release();
        _cur_entry = NULL;
    }
    _error.set_type(ERROR_TYPE_STATE_MACHINE);
    _error.status().set_error(ESTATEMACHINE, 
            "StateMachine meet critical error when applying one "
            " or more tasks since index=%" PRId64 ", %s", _cur_index,
            (st ? st->error_cstr() : "none"));
}

void IteratorImpl::run_the_rest_closure_with_error() {
    for (int64_t i = std::max(_cur_index, _first_closure_index);
            i <= _committed_index; ++i) {
        Closure* done = (*_closure)[i - _first_closure_index];
        if (done) {
            done->status() = _error.status();
            run_closure_in_bthread(done);
        }
    }
}

}  //  namespace braft

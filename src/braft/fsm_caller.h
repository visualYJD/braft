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

#ifndef  BRAFT_FSM_CALLER_H
#define  BRAFT_FSM_CALLER_H

#include <chrono>                                // std::chrono::system_clock
#include <vector>
#include <gflags/gflags.h>                       // DECLARE_bool
#include <butil/atomicops.h>                     // butil::atomic
#include <butil/macros.h>                        // BAIDU_CACHELINE_ALIGNMENT
#include <bthread/bthread.h>
#include <bthread/execution_queue.h>
#include "braft/ballot_box.h"
#include "braft/closure_queue.h"
#include "braft/macros.h"
#include "braft/log_entry.h"
#include "braft/lease.h"

// Whether the commit->apply path stamps wall-clock times into the CommitTrail
// and hands them to the StateMachine through Iterator. Hot-flippable.
DECLARE_bool(raft_enable_commit_trace);

namespace braft {

class NodeImpl;
class LogManager;
class StateMachine;
class SnapshotMeta;
class OnErrorClousre;
struct LogEntry;
class LeaderChangeContext;

// The clock every commit-trace stamp is taken with: CLOCK_REALTIME in
// nanoseconds, as std::chrono::system_clock reports it. The StateMachine on
// top of us stamps its own requests with that clock, and the whole point of
// the trace is that it can subtract our stamps from its own. It is NOT
// butil::cpuwide_time_ns(): that counts TSC ticks since boot and is not
// comparable with anything taken outside braft.
//
// Returns 0 when tracing is off. Every stamp on the path goes through this
// one function so that flipping the flag at runtime costs a well-predicted
// branch per stamp and nothing else, and so that 0 has a single meaning
// downstream: unknown.
inline int64_t commit_trace_now_ns() {
    if (!FLAGS_raft_enable_commit_trace) {
        return 0;
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

// Remembers, for the most recent commit notifications of one node, which
// range of log indexes each notification committed, when the BallotBox raised
// the commit index over that range and when the COMMITTED task carrying it
// was about to be pushed into the FSMCaller queue. The FSM bthread reads it
// while iterating over a batch, so the StateMachine can split "quorum
// reached" -> "on_apply entered" per log entry instead of only seeing the
// process-wide bvars.
//
// Threading. Every voter's ack arrives on its own thread: the leader's own
// vote from the LogManager disk thread (LeaderStableClosure), each follower's
// from that follower's Replicator, plus the follower path through
// set_last_committed_index. Each of them reserves a ticket while it still
// holds the BallotBox mutex, right where it advanced the commit index, so
// ticket order is range order. It fills the slot only after the mutex is
// dropped, though, so several writers can be inside record() at once, a
// slow one can publish after a newer ticket already queued its task (the
// FSM bthread then finds nothing for that range until it lands: a counted
// miss, or a hit with stamps later than its own dequeue stamp), and a very
// slow one can get there after the ring has gone round. record() is therefore lock free and defensive: it claims the
// slot with a CAS on the slot's seq, fills it, then publishes with a release
// store, and gives up (a counted drop) rather than write into a slot that
// another writer is still filling or that a newer ticket already owns.
// lookup() runs on the FSM bthread only and reads a slot the way a seqlock
// reader does: seq must show the same published ticket before and after the
// payload loads, otherwise the slot is being rewritten (skip it) or has
// already been reused by a newer ticket (the reader was lapped, and every
// older slot is gone too). Neither side ever waits for the other, which
// matters because the writer side is the latency we are trying to see.
//
// seq encoding: 0 empty, 2 * (ticket + 1) claimed by that ticket, and
// 2 * (ticket + 1) + 1 published by it. The claimed and published values of
// any two tickets are all distinct, whatever the ring size.
//
// Ranges rather than end points: a record that only said "committed up to
// 105" could not tell "this notification committed 95" from "95 was already
// committed before it", and once the record that really committed 95 had
// been overwritten the oldest survivor would have been returned as if it were
// the answer. With [first, last] an entry either falls inside exactly one
// record or its record is gone, which is reported as a miss. The ranges are
// ordered and disjoint because the BallotBox advances the commit index under
// its mutex and each record starts right after the previous end; they are
// contiguous while tracing stays on, and a hot flip off leaves a hole that
// lookup() simply reports as misses.
//
// There is deliberately no reset(). A Raft commit index never regresses,
// neither on the leader (commit_at only pops ballots forward) nor on a
// follower (set_last_committed_index rejects a smaller value), and it keeps
// growing across leader changes, so a record left over from before a role
// change can never cover an index committed after it. Stale slots are just
// walked past or overwritten.
class CommitTrail {
    DISALLOW_COPY_AND_ASSIGN(CommitTrail);
public:
    explicit CommitTrail(int32_t size);

    // Take the next ticket. One relaxed fetch_add, cheap enough to be called
    // with the BallotBox mutex held, which is what keeps tickets in range
    // order.
    uint64_t reserve() {
        return _write_count.fetch_add(1, butil::memory_order_relaxed);
    }

    // Fill |ticket|'s slot: the commit index advanced from |first_index| - 1
    // to |last_index| at |commit_time_ns|, and the COMMITTED task for it was
    // about to be queued at |enqueue_time_ns|. Safe to call from any number of
    // threads at once. Returns false when the record had to be dropped, see
    // above.
    bool record(uint64_t ticket, int64_t first_index, int64_t last_index,
                int64_t commit_time_ns, int64_t enqueue_time_ns);

    // What lookup() hands back: the stamps of the record that committed the
    // index asked for, the last index that same record covers (so a caller
    // walking consecutive indexes knows how far the answer stays valid), the
    // ticket it was found under (so the next lookup for a later index starts
    // right next to it), or, on eviction, the lowest index the ring still
    // knows anything about.
    struct Result {
        Result() : commit_time_ns(0), enqueue_time_ns(0), last_index(0)
                 , ticket(0), evicted_below(0) {}
        int64_t commit_time_ns;
        int64_t enqueue_time_ns;
        int64_t last_index;
        uint64_t ticket;
        int64_t evicted_below;
    };

    // Look for the record covering |log_index|.
    //   1   found, |out| filled in.
    //   0   not there: the record was dropped, was never made because
    //       tracing was off at the time, or has not landed yet because its
    //       notifier was preempted after the BallotBox unlock while a newer
    //       one queued the task that got the FSM bthread here.
    //  -1   evicted: everything the ring still holds starts above
    //       |log_index|; out->evicted_below says below which index the caller
    //       can stop asking, since anything that lands from now on is newer.
    // |hint_ticket|, when non-zero, is 1 + the ticket a previous lookup for a
    // smaller index answered from; the record for |log_index| is then the
    // next ticket up, or a few further when tickets in between were dropped.
    int lookup(int64_t log_index, uint64_t hint_ticket, Result* out) const;

private:
    struct Slot {
        // butil::atomic leaves the value indeterminate by default, and a
        // reader must never mistake garbage for a published ticket.
        Slot() : seq(0), first_index(0), last_index(0), commit_time_ns(0)
               , enqueue_time_ns(0) {}
        butil::atomic<uint64_t> seq;
        butil::atomic<int64_t> first_index;
        butil::atomic<int64_t> last_index;
        butil::atomic<int64_t> commit_time_ns;
        butil::atomic<int64_t> enqueue_time_ns;
    };

    // Read the slot ticket |n| lands in. 1: it holds exactly ticket n's
    // published record, now in the out params. 0: the slot is empty, still
    // being filled, or holds an older ticket. -1: a newer ticket has taken it
    // over, i.e. the reader has been lapped.
    int read_slot(uint64_t n, int64_t* first_index, int64_t* last_index,
                  int64_t* commit_time_ns, int64_t* enqueue_time_ns) const;

    // Ring; ticket n lands in _slots[n % _slots.size()]. _write_count only
    // ever grows, which is what makes the seq checks above meaningful.
    std::vector<Slot> _slots;
    butil::atomic<uint64_t> _write_count;
};

// Backing implementation of Iterator
class IteratorImpl {
    DISALLOW_COPY_AND_ASSIGN(IteratorImpl);
public:
    // Move to the next
    void next();
    LogEntry* entry() const { return _cur_entry; }
    bool is_good() const { return _cur_index <= _committed_index && !has_error(); }
    Closure* done() const;
    void set_error_and_rollback(size_t ntail, const butil::Status* st);
    bool has_error() const { return _error.type() != ERROR_TYPE_NONE; }
    const Error& error() const { return _error; }
    int64_t index() const { return _cur_index; }
    void run_the_rest_closure_with_error();
    // Commit-trace stamps of the current entry, see Iterator in raft.h for
    // what each one marks. 0 when unknown.
    int64_t commit_time_ns() const { return _commit_time_ns; }
    int64_t enqueue_time_ns() const { return _enqueue_time_ns; }
    int64_t dequeue_time_ns() const { return _dequeue_time_ns; }
    int64_t pre_apply_time_ns() const { return _pre_apply_time_ns; }
    void set_pre_apply_time_ns(int64_t ns) { _pre_apply_time_ns = ns; }
    // Shape of the batch this entry arrived in: the index range one
    // do_committed() call took responsibility for, and how many COMMITTED
    // notifications the execution queue merged into that call. A StateMachine
    // that applies the entries of an on_apply() one after another can take
    // index() - batch_first_index() as the number of entries of this batch it
    // already applied, i.e. how much head of line blocking this entry saw.
    //
    // Unlike the four stamps above these are always valid: they come from the
    // iteration itself rather than from the trace ring, so they do not depend
    // on FLAGS_raft_enable_commit_trace and are never 0 for lack of a record.
    // batch_last_index() is the committed index this batch was built for, so
    // batch_last_index() - batch_first_index() + 1 is the batch size even when
    // the StateMachine stops iterating early.
    int64_t batch_first_index() const { return _batch_first_index; }
    int64_t batch_last_index() const { return _committed_index; }
    int64_t merged_commit_count() const { return _merged_commits; }
private:
    // |trail| may be NULL; |dequeue_time_ns| == 0 turns the per-entry lookup
    // off for this batch, so that a flag flipped on half way through a batch
    // does not produce entries with a dequeue stamp missing.
    IteratorImpl(StateMachine* sm, LogManager* lm, 
                 std::vector<Closure*> *closure,
                 int64_t first_closure_index,
                 int64_t last_applied_index,
                 int64_t committed_index,
                 butil::atomic<int64_t>* applying_index,
                 const CommitTrail* trail,
                 int64_t dequeue_time_ns,
                 int64_t merged_commits);
    ~IteratorImpl() {}
    void load_commit_stamps();
friend class FSMCaller;
    StateMachine* _sm;
    LogManager* _lm;
    std::vector<Closure*> *_closure;
    int64_t _first_closure_index;
    int64_t _cur_index;
    int64_t _committed_index;
    LogEntry* _cur_entry;
    butil::atomic<int64_t>* _applying_index;
    Error _error;
    const CommitTrail* _trail;
    // last_applied_index + 1 as of the moment do_committed() built this
    // iterator, and the COMMITTED task count run() merged into that call.
    int64_t _batch_first_index;
    int64_t _merged_commits;
    int64_t _dequeue_time_ns;
    int64_t _pre_apply_time_ns;
    int64_t _commit_time_ns;
    int64_t _enqueue_time_ns;
    // Last index covered by the trail record the two stamps above came from,
    // where in the ring the record after it is expected, and the index below
    // which the ring has been found to hold nothing any more; all three keep
    // load_commit_stamps() from scanning the ring for every entry.
    int64_t _trail_last_index;
    uint64_t _trail_hint;
    int64_t _trail_evicted_below;
    // The process-wide queue wait is sampled from the first entry of a batch
    // whose record is still there.
    bool _queue_wait_sampled;
};

struct FSMCallerOptions {
    FSMCallerOptions() 
        : log_manager(NULL)
        , fsm(NULL)
        , after_shutdown(NULL)
        , closure_queue(NULL)
        , node(NULL)
        , usercode_in_pthread(false)
        , bootstrap_id()
    {}
    LogManager *log_manager;
    StateMachine *fsm;
    google::protobuf::Closure* after_shutdown;
    ClosureQueue* closure_queue;
    NodeImpl* node;
    bool usercode_in_pthread;
    LogId bootstrap_id;
};

class SaveSnapshotClosure : public Closure {
public:
    // TODO: comments
    virtual SnapshotWriter* start(const SnapshotMeta& meta) = 0;
};

class LoadSnapshotClosure : public Closure {
public:
    // TODO: comments
    virtual SnapshotReader* start() = 0;
};

class BAIDU_CACHELINE_ALIGNMENT FSMCaller {
public:
    FSMCaller();
    BRAFT_MOCK ~FSMCaller();
    int init(const FSMCallerOptions& options);
    int shutdown();
    // The commit index advanced from |first_committed_index| - 1 to
    // |committed_index|. |commit_ticket| is what reserve_commit_ticket()
    // returned for it and |commit_time_ns| the commit-trace stamp taken by
    // the caller right after the advance (see commit_trace_now_ns()); both
    // are 0 when tracing is off.
    BRAFT_MOCK int on_committed(int64_t committed_index,
                                int64_t first_committed_index,
                                uint64_t commit_ticket,
                                int64_t commit_time_ns);
    // Reserve the commit-trace ticket for the notification the caller is
    // about to make, while it still holds the BallotBox mutex, so that the
    // tickets come out in commit order. Returns 1 + the ticket, or 0 when
    // tracing is off or this caller was never init()'d.
    uint64_t reserve_commit_ticket();
    BRAFT_MOCK int on_snapshot_load(LoadSnapshotClosure* done);
    BRAFT_MOCK int on_snapshot_save(SaveSnapshotClosure* done);
    int on_leader_stop(const butil::Status& status);
    int on_leader_start(int64_t term, int64_t lease_epoch);
    int on_start_following(const LeaderChangeContext& start_following_context);
    int on_stop_following(const LeaderChangeContext& stop_following_context);
    BRAFT_MOCK int on_error(const Error& e);
    int64_t last_applied_index() const {
        return _last_applied_index.load(butil::memory_order_relaxed);
    }
    int64_t applying_index() const;
    void describe(std::ostream& os, bool use_html);
    void join();
private:

friend class IteratorImpl;

    enum TaskType {
        IDLE,
        COMMITTED,
        SNAPSHOT_SAVE,
        SNAPSHOT_LOAD,
        LEADER_STOP,
        LEADER_START,
        START_FOLLOWING,
        STOP_FOLLOWING,
        ERROR,
    };

    struct LeaderStartContext {
        LeaderStartContext(int64_t term_, int64_t lease_epoch_)
            : term(term_), lease_epoch(lease_epoch_)
        {}

        int64_t term;
        int64_t lease_epoch;
    };

    struct ApplyTask {
        TaskType type;
        union {
            // For applying log entry (including configuration change)
            int64_t committed_index;
            
            // For on_leader_start
            LeaderStartContext* leader_start_context;
            
            // For on_leader_stop
            butil::Status* status;    

            // For on_start_following and on_stop_following
            LeaderChangeContext* leader_change_context;

            // For other operation
            Closure* done;
        };
    };

    static double get_cumulated_cpu_time(void* arg);
    static int run(void* meta, bthread::TaskIterator<ApplyTask>& iter);
    void do_shutdown(); //Closure* done);
    // |merged_commits| is how many COMMITTED tasks run() merged into this
    // call; it is only carried through to the Iterator for diagnostics.
    void do_committed(int64_t committed_index, int64_t merged_commits);
    void do_cleared(int64_t log_index, Closure* done, int error_code);
    void do_snapshot_save(SaveSnapshotClosure* done);
    void do_snapshot_load(LoadSnapshotClosure* done);
    void do_on_error(OnErrorClousre* done);
    void do_leader_stop(const butil::Status& status);
    void do_leader_start(const LeaderStartContext& leader_start_context);
    void do_start_following(const LeaderChangeContext& start_following_context);
    void do_stop_following(const LeaderChangeContext& stop_following_context);
    void set_error(const Error& e);
    bool pass_by_status(Closure* done);

    bthread::ExecutionQueueId<ApplyTask> _queue_id;
    LogManager *_log_manager;
    StateMachine *_fsm;
    ClosureQueue* _closure_queue;
    butil::atomic<int64_t> _last_applied_index;
    int64_t _last_applied_term;
    google::protobuf::Closure* _after_shutdown;
    NodeImpl* _node;
    TaskType _cur_task;
    butil::atomic<int64_t> _applying_index;
    Error _error;
    bool _queue_started;
    // Owned. Sized from FLAGS_raft_commit_trace_slots in init().
    CommitTrail* _commit_trail;
};

};

#endif  //BRAFT_FSM_CALLER_H

use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, AcqRel, Relaxed}};
use std::sync::{Condvar, Mutex};
use std::thread;

// Defer unwinding so the pool can finish jobs that borrow from the caller.
fn catch_panic<T>(f: impl FnOnce() -> T) -> thread::Result<T> {
    catch_unwind(AssertUnwindSafe(f))
}

fn unwrap_or_resume<T>(result: thread::Result<T>) -> T {
    result.unwrap_or_else(|payload| resume_unwind(payload))
}

enum Job<'a> {
    Run(Box<dyn FnOnce() + Send + 'a>),
    Stop,
}

#[derive(Default)]
pub(crate) struct JobsPool {
    jobs: Mutex<Vec<Job<'static>>>,
    changed: Condvar,
}

impl JobsPool {
    fn push(&self, job: Job<'static>) {
        self.jobs.lock().unwrap().push(job);
        self.changed.notify_one();
    }

    fn pop(&self) -> Job<'_> {
        let mut jobs = self.jobs.lock().unwrap();
        while jobs.is_empty() {
            jobs = self.changed.wait(jobs).unwrap();
        }
        if matches!(jobs.last(), Some(Job::Stop)) {
            // Leave Stop queued so every worker sees it before exiting.
            self.changed.notify_one();
            return Job::Stop;
        }
        jobs.pop().unwrap()
    }

    pub(crate) fn with_threads<R>(width: usize, f: impl FnOnce(&JobsPool) -> R) -> R {
        assert!(width > 0);
        let pool = JobsPool::default();
        thread::scope(|scope| {
            let result = catch_panic(|| {
                for _ in 1..width {
                    scope.spawn(|| {
                        while let Job::Run(run) = pool.pop() {
                            run();
                        }
                    });
                }
                f(&pool)
            });
            pool.push(Job::Stop);
            unwrap_or_resume(result)
        })
    }

    pub(crate) fn map_par<T: Send, R: Send>(
        &self,
        items: impl ExactSizeIterator<Item = T>,
        map: impl Fn(T) -> R + Sync,
    ) -> Vec<R> {
        let remaining = AtomicUsize::new(0);
        let mut slots: Vec<_> = (0..items.len()).map(|_| None).collect();
        let mut pending = Vec::with_capacity(slots.len());
        let map = &map;
        for (item, slot) in items.zip(&mut slots) {
            let remaining = &remaining;
            pending.push(Job::Run(Box::new(move || {
                *slot = Some(catch_panic(|| map(item)));
                if remaining.fetch_sub(1, AcqRel) == 1 {
                    // Synchronize with a caller between its done check and wait.
                    let _guard = self.jobs.lock().unwrap();
                    self.changed.notify_all();
                }
            })));
        }
        remaining.store(pending.len(), Relaxed);

        // Unwinding past the join would invalidate outstanding borrows.
        catch_panic(|| {
            for job in pending {
                // SAFETY: The join waits for every job's decrement before its
                // borrowed inputs and slot go out of scope. An unwind here aborts.
                // The subsequent wakeup uses only the pool, which outlives its workers.
                self.push(unsafe { std::mem::transmute::<Job<'_>, Job<'static>>(job) });
            }
            let mut jobs = self.jobs.lock().unwrap();
            while remaining.load(Acquire) != 0 {
                match jobs.pop() {
                    Some(Job::Run(run)) => {
                        drop(jobs);
                        run();
                        jobs = self.jobs.lock().unwrap();
                    }
                    Some(Job::Stop) => unreachable!("shutdown follows the last map_par"),
                    None => jobs = self.changed.wait(jobs).unwrap(),
                }
            }
        }).unwrap_or_else(|_| std::process::abort());
        slots.into_iter().map(|slot| unwrap_or_resume(slot.unwrap())).collect()
    }
}

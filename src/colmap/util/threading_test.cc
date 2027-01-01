// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/util/threading.h"

#include "colmap/util/logging.h"

#include <stdexcept>

#include <gtest/gtest.h>

namespace colmap {
namespace {

namespace {

// Custom implementation of std::barrier that allows us to execute the below
// tests deterministically.
class Barrier {
 public:
  Barrier() : Barrier(2) {}

  explicit Barrier(const size_t count)
      : threshold_(count), count_(count), generation_(0) {}

  void Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    auto current_generation = generation_;
    if (!--count_) {
      ++generation_;
      count_ = threshold_;
      condition_.notify_all();
    } else {
      condition_.wait(lock, [this, current_generation] {
        return current_generation != generation_;
      });
    }
  }

 private:
  std::mutex mutex_;
  std::condition_variable condition_;
  const size_t threshold_;
  size_t count_;
  size_t generation_;
};

}  // namespace

// IMPORTANT: EXPECT_TRUE_* macros are not thread-safe,
//            so we use glog's CHECK macros inside threads.

TEST(Thread, Wait) {
  class TestThread : public Thread {
   public:
    Barrier startBarrier;
    Barrier endBarrier;

    void Run() override {
      startBarrier.Wait();
      endBarrier.Wait();
    }
  };

  TestThread thread;
  EXPECT_FALSE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.Start();

  thread.startBarrier.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_TRUE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.endBarrier.Wait();
  thread.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_TRUE(thread.IsFinished());
}

TEST(Thread, WaitRethrowsException) {
  class TestThread : public Thread {
   public:
    void Run() override { throw std::runtime_error("Error"); }
  };

  TestThread thread;
  bool saw_error_in_callback = false;
  thread.AddCallback(Thread::FINISHED_CALLBACK,
                     [&]() { saw_error_in_callback = thread.HasError(); });
  EXPECT_FALSE(thread.HasError());
  thread.Start();
  EXPECT_THROW(thread.Wait(), std::runtime_error);
  EXPECT_TRUE(thread.IsFinished());
  EXPECT_TRUE(saw_error_in_callback);
  EXPECT_FALSE(thread.HasError());
  // The exception is only rethrown once.
  EXPECT_NO_THROW(thread.Wait());
  // A thread that fails before signaling its setup does not block the caller.
  thread.Start();
  EXPECT_FALSE(thread.CheckValidSetup());
  EXPECT_THROW(thread.Wait(), std::runtime_error);
}

TEST(Thread, StartedCallbackExceptionSkipsRunAndFinishes) {
  class TestThread : public Thread {
   public:
    bool run_called = false;
    void Run() override { run_called = true; }
  };

  TestThread thread;
  bool finished_callback_called = false;
  thread.AddCallback(Thread::STARTED_CALLBACK,
                     []() { throw std::runtime_error("Start failed"); });
  thread.AddCallback(Thread::FINISHED_CALLBACK,
                     [&]() { finished_callback_called = true; });
  thread.Start();
  EXPECT_FALSE(thread.CheckValidSetup());
  EXPECT_THROW(thread.Wait(), std::runtime_error);
  EXPECT_FALSE(thread.run_called);
  EXPECT_TRUE(thread.IsFinished());
  EXPECT_TRUE(finished_callback_called);
  EXPECT_NO_THROW(thread.Wait());
}

TEST(Thread, FinishedCallbackExceptionStillRunsCleanup) {
  class TestThread : public Thread {
   public:
    void Run() override {}
  };

  TestThread thread;
  bool should_throw = true;
  int cleanup_calls = 0;
  thread.AddCallback(Thread::FINISHED_CALLBACK, [&]() {
    if (should_throw) {
      throw std::runtime_error("Finish failed");
    }
  });
  thread.AddCallback(Thread::FINISHED_CALLBACK, [&]() {
    EXPECT_TRUE(thread.IsFinished());
    EXPECT_EQ(thread.HasError(), should_throw);
    ++cleanup_calls;
  });

  thread.Start();
  EXPECT_THROW(thread.Wait(), std::runtime_error);
  EXPECT_EQ(cleanup_calls, 1);
  EXPECT_NO_THROW(thread.Wait());

  should_throw = false;
  thread.Start();
  EXPECT_NO_THROW(thread.Wait());
  EXPECT_EQ(cleanup_calls, 2);
}

TEST(Thread, FinishedCallbackExceptionPreservesRunException) {
  class TestThread : public Thread {
   public:
    void Run() override { throw std::runtime_error("Run failed"); }
  };

  TestThread thread;
  bool cleanup_called = false;
  thread.AddCallback(Thread::FINISHED_CALLBACK,
                     []() { throw std::logic_error("Finish failed"); });
  thread.AddCallback(Thread::FINISHED_CALLBACK,
                     [&]() { cleanup_called = true; });
  thread.Start();
  EXPECT_THROW(thread.Wait(), std::runtime_error);
  EXPECT_TRUE(cleanup_called);
  EXPECT_NO_THROW(thread.Wait());
}

TEST(Thread, Pause) {
  class TestThread : public Thread {
   public:
    Barrier startBarrier;
    Barrier pauseBarrier;
    Barrier pausedBarrier;
    Barrier resumedBarrier;
    Barrier endBarrier;

    void Run() override {
      startBarrier.Wait();
      pauseBarrier.Wait();
      pausedBarrier.Wait();
      BlockIfPaused();
      resumedBarrier.Wait();
      endBarrier.Wait();
    }
  };

  TestThread thread;
  EXPECT_FALSE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.Start();

  thread.startBarrier.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_TRUE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.pauseBarrier.Wait();
  thread.Pause();
  thread.pausedBarrier.Wait();
  while (!thread.IsPaused() || thread.IsRunning()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_TRUE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.Resume();
  thread.resumedBarrier.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_TRUE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.endBarrier.Wait();
  thread.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_TRUE(thread.IsFinished());
}

TEST(Thread, PauseStop) {
  class TestThread : public Thread {
   public:
    Barrier startBarrier;
    Barrier pauseBarrier;
    Barrier pausedBarrier;
    Barrier resumedBarrier;
    Barrier stopBarrier;
    Barrier stoppingBarrier;
    Barrier stoppedBarrier;
    Barrier endBarrier;

    void Run() override {
      startBarrier.Wait();
      pauseBarrier.Wait();
      pausedBarrier.Wait();
      BlockIfPaused();
      resumedBarrier.Wait();
      stopBarrier.Wait();
      stoppingBarrier.Wait();

      if (IsStopped()) {
        stoppedBarrier.Wait();
        endBarrier.Wait();
        return;
      }
    }
  };

  TestThread thread;
  EXPECT_FALSE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.Start();

  thread.startBarrier.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_TRUE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.pauseBarrier.Wait();
  thread.Pause();
  thread.pausedBarrier.Wait();
  while (!thread.IsPaused() || thread.IsRunning()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_TRUE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.Resume();
  thread.resumedBarrier.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_TRUE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.stopBarrier.Wait();
  thread.Stop();
  thread.stoppingBarrier.Wait();
  thread.stoppedBarrier.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_TRUE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_TRUE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.endBarrier.Wait();
  thread.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_TRUE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_TRUE(thread.IsFinished());
}

TEST(Thread, Restart) {
  class TestThread : public Thread {
   public:
    Barrier startBarrier;
    Barrier endBarrier;

    void Run() override {
      startBarrier.Wait();
      endBarrier.Wait();
    }
  };

  TestThread thread;
  EXPECT_FALSE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  for (size_t i = 0; i < 2; ++i) {
    thread.Start();

    thread.startBarrier.Wait();
    EXPECT_TRUE(thread.IsStarted());
    EXPECT_FALSE(thread.IsStopped());
    EXPECT_FALSE(thread.IsPaused());
    EXPECT_TRUE(thread.IsRunning());
    EXPECT_FALSE(thread.IsFinished());

    thread.endBarrier.Wait();
    thread.Wait();
    EXPECT_TRUE(thread.IsStarted());
    EXPECT_FALSE(thread.IsStopped());
    EXPECT_FALSE(thread.IsPaused());
    EXPECT_FALSE(thread.IsRunning());
    EXPECT_TRUE(thread.IsFinished());
  }
}

TEST(Thread, ValidSetup) {
  class TestThread : public Thread {
   public:
    Barrier startBarrier;
    Barrier signalBarrier;
    Barrier endBarrier;

    void Run() override {
      startBarrier.Wait();
      SignalValidSetup();
      signalBarrier.Wait();
      endBarrier.Wait();
    }
  };

  TestThread thread;
  EXPECT_FALSE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.Start();

  thread.startBarrier.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_TRUE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.signalBarrier.Wait();
  EXPECT_TRUE(thread.CheckValidSetup());

  thread.endBarrier.Wait();
  thread.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_TRUE(thread.IsFinished());
}

TEST(Thread, InvalidSetup) {
  class TestThread : public Thread {
   public:
    Barrier startBarrier;
    Barrier signalBarrier;
    Barrier endBarrier;

    void Run() override {
      startBarrier.Wait();
      SignalInvalidSetup();
      signalBarrier.Wait();
      endBarrier.Wait();
    }
  };

  TestThread thread;
  EXPECT_FALSE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.Start();

  thread.startBarrier.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_TRUE(thread.IsRunning());
  EXPECT_FALSE(thread.IsFinished());

  thread.signalBarrier.Wait();
  EXPECT_FALSE(thread.CheckValidSetup());

  thread.endBarrier.Wait();
  thread.Wait();
  EXPECT_TRUE(thread.IsStarted());
  EXPECT_FALSE(thread.IsStopped());
  EXPECT_FALSE(thread.IsPaused());
  EXPECT_FALSE(thread.IsRunning());
  EXPECT_TRUE(thread.IsFinished());
}

TEST(Thread, Callback) {
  class TestThread : public Thread {
   public:
    enum Callbacks {
      CALLBACK1,
      CALLBACK2,
    };

    TestThread() {
      RegisterCallback(CALLBACK1);
      RegisterCallback(CALLBACK2);
    }

   private:
    void Run() override {
      Callback(CALLBACK1);
      Callback(CALLBACK2);
    }
  };

  bool called_back1 = false;
  std::function<void()> CallbackFunc1 = [&called_back1]() {
    called_back1 = true;
  };

  bool called_back2 = false;
  std::function<void()> CallbackFunc2 = [&called_back2]() {
    called_back2 = true;
  };

  bool called_back3 = false;
  std::function<void()> CallbackFunc3 = [&called_back3]() {
    called_back3 = true;
  };

  TestThread thread;
  thread.AddCallback(TestThread::CALLBACK1, CallbackFunc1);
  thread.Start();
  thread.Wait();
  EXPECT_TRUE(called_back1);
  EXPECT_FALSE(called_back2);
  EXPECT_FALSE(called_back3);

  called_back1 = false;
  called_back2 = false;
  thread.AddCallback(TestThread::CALLBACK2, CallbackFunc2);
  thread.Start();
  thread.Wait();
  EXPECT_TRUE(called_back1);
  EXPECT_TRUE(called_back2);
  EXPECT_FALSE(called_back3);

  called_back1 = false;
  called_back2 = false;
  called_back3 = false;
  thread.AddCallback(TestThread::CALLBACK1, CallbackFunc3);
  thread.Start();
  thread.Wait();
  EXPECT_TRUE(called_back1);
  EXPECT_TRUE(called_back2);
  EXPECT_TRUE(called_back3);
}

TEST(Thread, DefaultCallback) {
  class TestThread : public Thread {
   public:
    Barrier startBarrier;
    Barrier signalBarrier;
    Barrier endBarrier;

    void Run() override {
      startBarrier.Wait();
      endBarrier.Wait();
    }
  };

  bool called_back1 = false;
  std::function<void()> CallbackFunc1 = [&called_back1]() {
    called_back1 = true;
  };

  bool called_back2 = false;
  std::function<void()> CallbackFunc2 = [&called_back2]() {
    called_back2 = true;
  };

  TestThread thread;
  thread.AddCallback(TestThread::STARTED_CALLBACK, CallbackFunc1);
  thread.AddCallback(TestThread::FINISHED_CALLBACK, CallbackFunc2);
  thread.Start();
  thread.startBarrier.Wait();
  EXPECT_TRUE(called_back1);
  EXPECT_FALSE(called_back2);
  thread.endBarrier.Wait();
  thread.Wait();
  EXPECT_TRUE(called_back1);
  EXPECT_TRUE(called_back2);
}

TEST(ThreadPool, NoArgNoReturn) {
  std::function<void()> Func = []() {
    std::this_thread::sleep_for(std::chrono::microseconds(1));
  };

  ThreadPool pool(4);
  std::vector<std::shared_future<void>> futures;
  futures.reserve(100);
  for (int i = 0; i < 100; ++i) {
    futures.push_back(pool.AddTask(Func));
  }

  for (auto& future : futures) {
    future.get();
  }
}

TEST(ThreadPool, ArgNoReturn) {
  std::function<void(int)> Func = [](int num) {
    for (int i = 0; i < 100; ++i) {
      num += i;
    }
  };

  ThreadPool pool(4);
  std::vector<std::shared_future<void>> futures;
  futures.reserve(100);
  for (int i = 0; i < 100; ++i) {
    futures.push_back(pool.AddTask(Func, i));
  }

  for (auto& future : futures) {
    future.get();
  }
}

TEST(ThreadPool, NoArgReturn) {
  std::function<int()> Func = []() { return 0; };

  ThreadPool pool(4);
  std::vector<std::shared_future<int>> futures;
  futures.reserve(100);
  for (int i = 0; i < 100; ++i) {
    futures.push_back(pool.AddTask(Func));
  }

  for (auto& future : futures) {
    (void)future.get();
  }
}

TEST(ThreadPool, ArgReturn) {
  std::function<int(int)> Func = [](int num) {
    for (int i = 0; i < 100; ++i) {
      num += i;
    }
    return num;
  };

  ThreadPool pool(4);
  std::vector<std::shared_future<int>> futures;
  futures.reserve(100);
  for (int i = 0; i < 100; ++i) {
    futures.push_back(pool.AddTask(Func, i));
  }

  for (auto& future : futures) {
    (void)future.get();
  }
}

TEST(ThreadPool, Stop) {
  std::function<int(int)> Func = [](int num) {
    for (int i = 0; i < 100; ++i) {
      num += i;
    }
    return num;
  };

  ThreadPool pool(4);
  std::vector<std::shared_future<int>> futures;
  futures.reserve(100);
  for (int i = 0; i < 100; ++i) {
    futures.push_back(pool.AddTask(Func, i));
  }

  pool.Stop();

  EXPECT_THROW(pool.AddTask(Func, 100), std::runtime_error);

  pool.Stop();
}

TEST(ThreadPool, Wait) {
  std::vector<uint8_t> results(100, 0);
  std::function<void(int)> Func = [&results](const int num) {
    results[num] = 1;
  };

  ThreadPool pool(4);
  pool.Wait();

  for (size_t i = 0; i < results.size(); ++i) {
    pool.AddTask(Func, i);
  }

  pool.Wait();

  for (const auto result : results) {
    EXPECT_EQ(result, 1);
  }
}

TEST(ThreadPool, WaitEverytime) {
  std::vector<uint8_t> results(4, 0);
  std::function<void(int)> Func = [&results](const int num) {
    results[num] = 1;
  };

  ThreadPool pool(4);

  for (size_t i = 0; i < results.size(); ++i) {
    pool.AddTask(Func, i);
    pool.Wait();

    for (size_t j = 0; j < results.size(); ++j) {
      if (j <= i) {
        EXPECT_EQ(results[j], 1);
      } else {
        EXPECT_EQ(results[j], 0);
      }
    }
  }

  pool.Wait();
}

TEST(ThreadPool, GetThreadIndex) {
  ThreadPool pool(4);

  std::vector<int> results(100, -1);
  std::function<void(int)> Func = [&](const int num) {
    results[num] = pool.GetThreadIndex();
  };

  for (size_t i = 0; i < results.size(); ++i) {
    pool.AddTask(Func, i);
  }

  pool.Wait();

  for (const auto result : results) {
    EXPECT_GE(result, 0);
    EXPECT_LE(result, 3);
  }
}

TEST(ThreadPool, FuturePropagatesException) {
  ThreadPool pool(1);
  auto future = pool.AddTask([]() { throw std::runtime_error("Error"); });
  EXPECT_THROW(future.get(), std::runtime_error);
  EXPECT_THROW(pool.Wait(), AggregateException);
}

TEST(ThreadPool, WaitPropagatesException) {
  ThreadPool pool(1);
  pool.AddTask([]() { throw std::runtime_error("Error"); });
  EXPECT_THROW(pool.Wait(), AggregateException);
  EXPECT_NO_THROW(pool.Wait());
}

TEST(ThreadPool, WaitPropagatesExceptionWithReturnValue) {
  ThreadPool pool(1);
  pool.AddTask([]() -> int { throw std::runtime_error("Error"); });
  EXPECT_THROW(pool.Wait(), AggregateException);
  EXPECT_NO_THROW(pool.Wait());
}

TEST(ThreadPool, WaitPropagatesMultipleExceptions) {
  ThreadPool pool(1);
  pool.AddTask([]() { throw std::runtime_error("Error 1"); });
  pool.AddTask([]() { throw std::runtime_error("Error 2"); });

  try {
    pool.Wait();
    FAIL() << "Expected AggregateException";
  } catch (const AggregateException& e) {
    EXPECT_EQ(e.exceptions().size(), 2);
  }
  EXPECT_NO_THROW(pool.Wait());
}

TEST(ThreadPool, StopPropagatesException) {
  ThreadPool pool(1);
  const auto task = pool.AddTask([]() { throw std::runtime_error("Error"); });
  EXPECT_THROW(task.get(), std::runtime_error);
  EXPECT_THROW(pool.Stop(), AggregateException);
  EXPECT_THROW(pool.AddTask([]() {}), std::runtime_error);
  EXPECT_NO_THROW(pool.Stop());
}

TEST(ThreadPool, StopJoinsRunningAndCancelsPendingTasks) {
  for (const bool should_throw : {false, true}) {
    ThreadPool pool(1);
    std::promise<void> started;
    std::promise<std::shared_future<void>> pending_task;
    auto pending_task_ready = pending_task.get_future();
    const auto running = pool.AddTask([&]() {
      started.set_value();
      // Stop cancels the queued task before the running task finishes.
      pending_task_ready.get().wait();
      if (should_throw) {
        throw std::runtime_error("Error during stop");
      }
      return 42;
    });
    started.get_future().wait();
    bool pending_task_ran = false;
    const auto pending = pool.AddTask([&]() { pending_task_ran = true; });
    pending_task.set_value(pending);

    if (should_throw) {
      EXPECT_THROW(pool.Stop(), AggregateException);
      EXPECT_THROW((void)running.get(), std::runtime_error);
    } else {
      EXPECT_NO_THROW(pool.Stop());
      EXPECT_EQ(running.get(), 42);
    }
    EXPECT_FALSE(pending_task_ran);
    EXPECT_THROW(pending.get(), std::future_error);
    EXPECT_NO_THROW(pool.Stop());
    EXPECT_NO_THROW(pool.Wait());
  }
}

TEST(ThreadPool, FutureAndWaitPropagatesException) {
  ThreadPool pool(1);
  auto future = pool.AddTask([]() { throw std::runtime_error("Error"); });
  EXPECT_THROW(future.get(), std::runtime_error);
  EXPECT_THROW(pool.Wait(), AggregateException);
  EXPECT_NO_THROW(pool.Wait());
}

TEST(ThreadPool, CatchAggregateException) {
  ThreadPool pool(1);
  pool.AddTask([]() { throw std::runtime_error("Error 1"); });
  pool.AddTask([]() { throw std::runtime_error("Error 2"); });

  bool caught = false;
  try {
    pool.Wait();
  } catch (const AggregateException& e) {
    caught = true;
    EXPECT_EQ(e.exceptions().size(), 2);
  }
  EXPECT_TRUE(caught);
}

TEST(ThreadPool, AggregateExceptionMessage) {
  ThreadPool pool(1);
  pool.AddTask([]() { throw std::runtime_error("First error message"); });
  pool.AddTask([]() { throw std::runtime_error("Second error message"); });

  try {
    pool.Wait();
    FAIL() << "Expected AggregateException";
  } catch (const AggregateException& e) {
    std::string what = e.what();
    // Order of exceptions is non-deterministic, so check components separately.
    EXPECT_TRUE(what.find("2 task(s) threw exception(s):") == 0);
    EXPECT_TRUE(what.find("First error message") != std::string::npos);
    EXPECT_TRUE(what.find("Second error message") != std::string::npos);
  }
}

TEST(JobQueue, SingleProducerSingleConsumer) {
  JobQueue<int> job_queue;

  // IMPORTANT: EXPECT_TRUE_* macros are not thread-safe,
  //            so we use glog's CHECK macros inside threads.

  std::thread producer_thread([&job_queue]() {
    for (int i = 0; i < 10; ++i) {
      CHECK(job_queue.Push(i));
    }
  });

  std::thread consumer_thread([&job_queue]() {
    CHECK_LE(job_queue.Size(), 10);
    for (int i = 0; i < 10; ++i) {
      const auto job = job_queue.Pop();
      CHECK(job.IsValid());
      CHECK_LT(job.Data(), 10);
    }
  });

  producer_thread.join();
  consumer_thread.join();
}

TEST(JobQueue, SingleProducerSingleConsumerMaxNumJobs) {
  JobQueue<int> job_queue(2);

  // IMPORTANT: EXPECT_TRUE_* macros are not thread-safe,
  //            so we use glog's CHECK macros inside threads.

  std::thread producer_thread([&job_queue]() {
    for (int i = 0; i < 10; ++i) {
      CHECK(job_queue.Push(i));
    }
  });

  std::thread consumer_thread([&job_queue]() {
    CHECK_LE(job_queue.Size(), 2);
    for (int i = 0; i < 10; ++i) {
      const auto job = job_queue.Pop();
      CHECK(job.IsValid());
      CHECK_LT(job.Data(), 10);
    }
  });

  producer_thread.join();
  consumer_thread.join();
}

TEST(JobQueue, MultipleProducerSingleConsumer) {
  JobQueue<int> job_queue(1);

  // IMPORTANT: EXPECT_TRUE_* macros are not thread-safe,
  //            so we use glog's CHECK macros inside threads.

  std::thread producer_thread1([&job_queue]() {
    for (int i = 0; i < 10; ++i) {
      CHECK(job_queue.Push(i));
    }
  });

  std::thread producer_thread2([&job_queue]() {
    for (int i = 0; i < 10; ++i) {
      CHECK(job_queue.Push(i));
    }
  });

  std::thread consumer_thread([&job_queue]() {
    CHECK_LE(job_queue.Size(), 1);
    for (int i = 0; i < 20; ++i) {
      const auto job = job_queue.Pop();
      CHECK(job.IsValid());
      CHECK_LT(job.Data(), 10);
    }
  });

  producer_thread1.join();
  producer_thread2.join();
  consumer_thread.join();
}

TEST(JobQueue, SingleProducerMultipleConsumer) {
  JobQueue<int> job_queue(1);

  // IMPORTANT: EXPECT_TRUE_* macros are not thread-safe,
  //            so we use glog's CHECK macros inside threads.

  std::thread producer_thread([&job_queue]() {
    for (int i = 0; i < 20; ++i) {
      CHECK(job_queue.Push(i));
    }
  });

  std::thread consumer_thread1([&job_queue]() {
    CHECK_LE(job_queue.Size(), 1);
    for (int i = 0; i < 10; ++i) {
      const auto job = job_queue.Pop();
      CHECK(job.IsValid());
      CHECK_LT(job.Data(), 20);
    }
  });

  std::thread consumer_thread2([&job_queue]() {
    CHECK_LE(job_queue.Size(), 1);
    for (int i = 0; i < 10; ++i) {
      const auto job = job_queue.Pop();
      CHECK(job.IsValid());
      CHECK_LT(job.Data(), 20);
    }
  });

  producer_thread.join();
  consumer_thread1.join();
  consumer_thread2.join();
}

TEST(JobQueue, MultipleProducerMultipleConsumer) {
  JobQueue<int> job_queue(1);

  // IMPORTANT: EXPECT_TRUE_* macros are not thread-safe,
  //            so we use glog's CHECK macros inside threads.

  std::thread producer_thread1([&job_queue]() {
    for (int i = 0; i < 10; ++i) {
      CHECK(job_queue.Push(i));
    }
  });

  std::thread producer_thread2([&job_queue]() {
    for (int i = 0; i < 10; ++i) {
      CHECK(job_queue.Push(i));
    }
  });

  std::thread consumer_thread1([&job_queue]() {
    CHECK_LE(job_queue.Size(), 1);
    for (int i = 0; i < 10; ++i) {
      const auto job = job_queue.Pop();
      CHECK(job.IsValid());
      CHECK_LT(job.Data(), 10);
    }
  });

  std::thread consumer_thread2([&job_queue]() {
    CHECK_LE(job_queue.Size(), 1);
    for (int i = 0; i < 10; ++i) {
      const auto job = job_queue.Pop();
      CHECK(job.IsValid());
      CHECK_LT(job.Data(), 10);
    }
  });

  producer_thread1.join();
  producer_thread2.join();
  consumer_thread1.join();
  consumer_thread2.join();
}

TEST(JobQueue, Wait) {
  JobQueue<int> job_queue;

  // IMPORTANT: EXPECT_TRUE_* macros are not thread-safe,
  //            so we use glog's CHECK macros inside threads.

  for (int i = 0; i < 10; ++i) {
    CHECK(job_queue.Push(i));
  }

  std::thread consumer_thread([&job_queue]() {
    CHECK_EQ(job_queue.Size(), 10);
    for (int i = 0; i < 10; ++i) {
      const auto job = job_queue.Pop();
      CHECK(job.IsValid());
      CHECK_EQ(job.Data(), i);
    }
  });

  job_queue.Wait();

  EXPECT_EQ(job_queue.Size(), 0);
  EXPECT_TRUE(job_queue.Push(0));
  EXPECT_TRUE(job_queue.Pop().IsValid());

  consumer_thread.join();
}

TEST(JobQueue, StopProducer) {
  JobQueue<int> job_queue(1);

  // IMPORTANT: EXPECT_TRUE_* macros are not thread-safe,
  //            so we use glog's CHECK macros inside threads.

  Barrier stopBarrier;
  std::thread producer_thread([&job_queue, &stopBarrier]() {
    CHECK(job_queue.Push(0));
    stopBarrier.Wait();
    CHECK(!job_queue.Push(0));
  });

  stopBarrier.Wait();
  EXPECT_EQ(job_queue.Size(), 1);

  job_queue.Stop();
  producer_thread.join();

  EXPECT_FALSE(job_queue.Push(0));
  EXPECT_FALSE(job_queue.Pop().IsValid());
}

TEST(JobQueue, StopConsumer) {
  JobQueue<int> job_queue(1);

  // IMPORTANT: EXPECT_TRUE_* macros are not thread-safe,
  //            so we use glog's CHECK macros inside threads.

  EXPECT_TRUE(job_queue.Push(0));

  Barrier pop_barrier;
  std::thread consumer_thread([&job_queue, &pop_barrier]() {
    const auto job = job_queue.Pop();
    CHECK(job.IsValid());
    CHECK_EQ(job.Data(), 0);
    pop_barrier.Wait();
    CHECK(!job_queue.Pop().IsValid());
  });

  pop_barrier.Wait();
  EXPECT_EQ(job_queue.Size(), 0);

  job_queue.Stop();
  consumer_thread.join();

  EXPECT_FALSE(job_queue.Push(0));
  EXPECT_FALSE(job_queue.Pop().IsValid());
}

TEST(JobQueue, StopUnblocksWait) {
  JobQueue<int> job_queue;
  EXPECT_TRUE(job_queue.Push(0));
  EXPECT_TRUE(job_queue.Push(1));

  Barrier wait_barrier;
  std::thread waiter_thread([&job_queue, &wait_barrier]() {
    wait_barrier.Wait();
    job_queue.Wait();
  });

  wait_barrier.Wait();
  job_queue.Stop();
  waiter_thread.join();

  // Wait() on an already-stopped non-empty queue returns immediately.
  EXPECT_EQ(job_queue.Size(), 2);
  job_queue.Wait();
}

TEST(JobQueue, Clear) {
  JobQueue<int> job_queue(1);

  EXPECT_TRUE(job_queue.Push(0));
  EXPECT_EQ(job_queue.Size(), 1);

  job_queue.Clear();
  EXPECT_EQ(job_queue.Size(), 0);
}

TEST(GetEffectiveNumThreads, Nominal) {
  EXPECT_GT(GetEffectiveNumThreads(-2), 0);
  EXPECT_GT(GetEffectiveNumThreads(-1), 0);
  EXPECT_GT(GetEffectiveNumThreads(0), 0);
  EXPECT_EQ(GetEffectiveNumThreads(1), 1);
  EXPECT_EQ(GetEffectiveNumThreads(2), 2);
  EXPECT_EQ(GetEffectiveNumThreads(3), 3);
}

}  // namespace
}  // namespace colmap

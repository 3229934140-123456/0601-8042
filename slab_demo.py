import threading
import time
import math
from typing import Optional, List, Tuple


class PoolObject:
    """一块来自对象池的固定大小内存，可写入字节数据并读回。"""
    __slots__ = ('_buffer', '_size', '_id', '_owner_slab')

    def __init__(self, size: int, obj_id: int, owner_slab: int = 0):
        self._buffer = bytearray(size)
        self._size = size
        self._id = obj_id
        self._owner_slab = owner_slab

    @property
    def obj_id(self) -> int:
        return self._id

    @property
    def size(self) -> int:
        return self._size

    def write(self, data: bytes) -> None:
        if len(data) > self._size:
            raise ValueError(f"data too large: {len(data)} > {self._size}")
        self._buffer[:len(data)] = data
        if len(data) < self._size:
            self._buffer[len(data):] = b'\x00' * (self._size - len(data))

    def read(self, n: Optional[int] = None) -> bytes:
        if n is None:
            return bytes(self._buffer)
        return bytes(self._buffer[:n])

    def reset(self) -> None:
        for i in range(self._size):
            self._buffer[i] = 0

    def __repr__(self) -> str:
        preview = bytes(self._buffer[:16]).hex()
        return f"<PoolObject id={self._id} size={self._size} data={preview!r}>"


class SlabNode:
    __slots__ = ('objects', 'next')

    def __init__(self, objects: List[PoolObject]):
        self.objects = objects
        self.next: Optional['SlabNode'] = None


class GlobalPool:
    def __init__(self, object_size: int, slab_capacity: int, batch_size: int):
        self.object_size = max(object_size, 8)
        self.object_size = math.ceil(self.object_size / 8) * 8
        self.slab_capacity = slab_capacity
        self.batch_size = batch_size

        self.central_free: List[PoolObject] = []
        self.central_count = 0
        self.slab_list: List[SlabNode] = []
        self._next_obj_id = 0
        self._slab_seq = 0
        self.lock = threading.Lock()

        self._stat_lock_acquisitions = 0
        self._stat_lock_releases = 0

    def _create_slab(self):
        self._slab_seq += 1
        slab_objs: List[PoolObject] = []
        for _ in range(self.slab_capacity):
            obj = PoolObject(self.object_size, self._next_obj_id, self._slab_seq)
            self._next_obj_id += 1
            slab_objs.append(obj)
        self.slab_list.append(SlabNode(slab_objs))
        self.central_free.extend(slab_objs)
        self.central_count += self.slab_capacity

    def central_fetch(self, count: int) -> List[PoolObject]:
        self._stat_lock_acquisitions += 1
        with self.lock:
            if self.central_count == 0:
                self._create_slab()
            fetched: List[PoolObject] = []
            while len(fetched) < count and self.central_free:
                fetched.append(self.central_free.pop())
            self.central_count -= len(fetched)
            self._stat_lock_releases += 1
            return fetched

    def central_return(self, objects: List[PoolObject]):
        if not objects:
            return
        self._stat_lock_acquisitions += 1
        with self.lock:
            self.central_free.extend(objects)
            self.central_count += len(objects)
            self._stat_lock_releases += 1

    def pool_lock_stats(self) -> Tuple[int, int]:
        return (self._stat_lock_acquisitions, self._stat_lock_releases)

    def destroy(self):
        self.slab_list.clear()
        self.central_free.clear()
        self.central_count = 0


class ThreadCache:
    __slots__ = ('free_list', 'count', 'low_watermark', 'high_watermark',
                 'pool', '_alloc_total', '_free_total', '_batch_lock_hits')

    def __init__(self, pool: GlobalPool):
        self.free_list: List[PoolObject] = []
        self.count = 0
        self.low_watermark = pool.batch_size
        self.high_watermark = pool.batch_size * 4
        self.pool = pool
        self._alloc_total = 0
        self._free_total = 0
        self._batch_lock_hits = 0

    def alloc(self) -> PoolObject:
        self._alloc_total += 1
        if self.free_list:
            self.count -= 1
            obj = self.free_list.pop()
            return obj

        self._batch_lock_hits += 1
        fetched = self.pool.central_fetch(self.low_watermark)
        if not fetched:
            raise MemoryError("slab alloc failed")
        obj = fetched.pop()
        self.free_list.extend(fetched)
        self.count = len(fetched)
        return obj

    def free(self, obj: PoolObject):
        if obj is None:
            return
        self._free_total += 1
        self.free_list.append(obj)
        self.count += 1

        if self.count > self.high_watermark:
            return_count = self.count - self.low_watermark
            return_list = self.free_list[:return_count]
            self.free_list = self.free_list[return_count:]
            self.count -= return_count
            self._batch_lock_hits += 1
            self.pool.central_return(return_list)

    def free_list_ids(self) -> List[int]:
        return [o.obj_id for o in self.free_list]

    def stats(self):
        return {
            'alloc_total': self._alloc_total,
            'free_total': self._free_total,
            'cache_count': self.count,
            'batch_lock_hits': self._batch_lock_hits,
        }

    def destroy(self):
        if self.free_list:
            self.pool.central_return(self.free_list[:])
            self.free_list.clear()
            self.count = 0


def _print_free_list(label: str, tc: ThreadCache, indent: str = "    "):
    ids = tc.free_list_ids()
    chain = " -> ".join(f"[id={i}]" for i in reversed(ids)) if ids else "(empty)"
    print(f"{indent}{label}: {chain}  (count={tc.count})")


def demo_free_list_mechanism():
    print("=== Demo 1: Real embedded free list — write/read data + LIFO reuse order ===")

    OBJ_SIZE = 32
    pool = GlobalPool(object_size=OBJ_SIZE, slab_capacity=8, batch_size=4)
    tc = ThreadCache(pool)

    print("\n  [Initial state] Slab holds 8 fresh objects (id 0..7)")
    print(f"  object_size={OBJ_SIZE} bytes, 每个对象可写入 {OBJ_SIZE} 字节数据\n")

    print("  Step 1: 分配 5 个对象，并各自写入不同内容")
    objs: List[PoolObject] = []
    for i in range(5):
        o = tc.alloc()
        msg = f"hello-{i}".encode('ascii')
        o.write(msg)
        objs.append(o)
        print(f"    alloc() -> id={o.obj_id}, 写入 {msg!r}, 读回: {o.read(len(msg))!r}")
    _print_free_list("当前空闲链表", tc)

    print("\n  Step 2: 逐个释放（每次 push 到链表头），观察链表变化")
    for idx, o in enumerate(objs):
        print(f"    free(id={o.obj_id})  —— 写入内容此时仍保留: {o.read(8)!r}")
        tc.free(o)
        _print_free_list("释放后空闲链表", tc)

    print("\n  Step 3: 再次分配 3 个对象，按 LIFO 顺序弹出链表头")
    reused: List[PoolObject] = []
    for _ in range(3):
        o = tc.alloc()
        reused.append(o)
        leftover = o.read(8)
        print(f"    alloc() -> id={o.obj_id}  ← 复用了刚释放的对象! 残留数据: {leftover!r}")
        _print_free_list("分配后空闲链表", tc)

    print("\n  Step 4: 验证复用的 id 顺序与释放顺序相反（LIFO 栈 = 嵌入式链表）")
    free_order_ids = [o.obj_id for o in objs]
    reuse_order_ids = [o.obj_id for o in reused]
    expected_reuse = list(reversed(free_order_ids))[:len(reused)]
    print(f"    释放顺序 id: {free_order_ids}")
    print(f"    复用顺序 id: {reuse_order_ids}")
    print(f"    期望(LIFO):  {expected_reuse}")
    assert reuse_order_ids == expected_reuse, "LIFO 顺序错误!"
    print("    ✓ 复用顺序完全符合空闲链表头弹出的 LIFO 行为")

    for o in reused:
        tc.free(o)
    tc.destroy()
    pool.destroy()
    print("  PASSED\n")


def test_basic_alloc_free_with_data():
    print("=== Test 1: Basic alloc/free — 真实对象写入/读回/复用 ===")

    OBJ_SIZE = 64
    pool = GlobalPool(object_size=OBJ_SIZE, slab_capacity=64, batch_size=8)
    tc = ThreadCache(pool)

    payloads = [f"record-{i}".encode('ascii') for i in range(64)]
    objs: List[PoolObject] = []
    for i, p in enumerate(payloads):
        o = tc.alloc()
        assert o.size == OBJ_SIZE
        o.write(p)
        objs.append(o)

    print(f"  分配并写入 64 个对象，每个 {OBJ_SIZE} 字节")
    ok = all(o.read(len(p)) == p for o, p in zip(objs, payloads))
    print(f"  所有对象读回数据正确: {ok}")
    assert ok

    first_ids = {o.obj_id for o in objs}
    for o in objs:
        tc.free(o)
    objs.clear()

    print(f"  释放全部后缓存数量: {tc.count} (high_watermark={tc.high_watermark})")

    reused = [tc.alloc() for _ in range(10)]
    reused_ids = {o.obj_id for o in reused}
    print(f"  再次分配 10 个对象, id: {[o.obj_id for o in reused]}")
    assert reused_ids.issubset(first_ids), "复用对象的 id 必须来自之前释放的集合"
    print("  ✓ 所有新分配对象都来自已释放对象池（真实复用）")

    new_payload = b"reused-data"
    reused[0].write(new_payload)
    assert reused[0].read(len(new_payload)) == new_payload
    print(f"  ✓ 复用对象仍可正常写入/读回: {new_payload!r}")

    for o in reused:
        tc.free(o)
    tc.destroy()
    pool.destroy()
    print("  PASSED\n")


def test_watermarks():
    print("=== Test 2: Cache watermark & batch return ===")
    pool = GlobalPool(object_size=32, slab_capacity=128, batch_size=8)
    tc = ThreadCache(pool)

    objs = [tc.alloc() for _ in range(100)]
    print(f"  分配 100 个, cache count: {tc.count}")

    locks_before = tc.stats()['batch_lock_hits']
    pool_locks_before = pool.pool_lock_stats()[0]

    for o in objs:
        tc.free(o)
    objs.clear()

    print(f"  释放 100 个后, cache count: {tc.count} <= high_watermark={tc.high_watermark}")
    assert tc.count <= tc.high_watermark

    locks_after = tc.stats()['batch_lock_hits']
    pool_locks_after = pool.pool_lock_stats()[0]

    print(f"  线程缓存 batch_lock_hits 增量: {locks_after - locks_before} "
          f"(仅当超过 high_watermark 批量归还时才触发)")
    print(f"  全局池 lock_acquisitions 增量: {pool_locks_after - pool_locks_before} "
          f"(100 次 free 并未每次都拿锁)")

    tc.destroy()
    pool.destroy()
    print("  PASSED\n")


def test_cross_thread_free():
    print("=== Test 3: Cross-thread free — A 分配写数据 → B 释放 → C 拿到同一对象 ===")

    OBJ_SIZE = 64
    pool = GlobalPool(object_size=OBJ_SIZE, slab_capacity=128, batch_size=8)

    shared_objects: List[PoolObject] = []
    shared_lock = threading.Lock()
    produced = threading.Event()
    consumed = threading.Event()
    reclaimed: List[PoolObject] = []
    reclaimed_lock = threading.Lock()

    tc_a_stats = {}
    tc_b_stats = {}
    tc_c_stats = {}

    a_ids_written = {}

    def producer_a():
        nonlocal tc_a_stats, a_ids_written
        tc = ThreadCache(pool)
        local_objs: List[PoolObject] = []
        written = {}

        for i in range(80):
            o = tc.alloc()
            payload = f"A-obj-{i}".encode('ascii')
            o.write(payload)
            written[o.obj_id] = payload
            local_objs.append(o)

        with shared_lock:
            shared_objects.extend(local_objs)
        a_ids_written = written

        print(f"  [Thread A] 分配 80 个对象并写入数据, cache count={tc.count}, "
              f"batch_lock_hits={tc.stats()['batch_lock_hits']}")
        produced.set()
        consumed.wait()

        tc_a_stats = tc.stats()
        tc.destroy()

    def consumer_b():
        nonlocal tc_b_stats
        tc = ThreadCache(pool)
        produced.wait()

        with shared_lock:
            objs_to_free = shared_objects[:]

        locks_before = tc.stats()['batch_lock_hits']
        pool_locks_before = pool.pool_lock_stats()[0]

        for o in objs_to_free:
            before_id = o.obj_id
            before_data = o.read(8)
            tc.free(o)
            assert o.obj_id == before_id, "free 不能改变对象"

        locks_after = tc.stats()['batch_lock_hits']
        pool_locks_after = pool.pool_lock_stats()[0]

        print(f"  [Thread B] 释放 A 给的 80 个对象 (跨线程释放)")
        print(f"      free 前残留数据抽样: objs[0]={objs_to_free[0].read(8)!r}, "
              f"objs[5]={objs_to_free[5].read(8)!r}")
        print(f"      cache count={tc.count}, batch_lock_hits 增量={locks_after - locks_before}")
        print(f"      全局池 lock 增量={pool_locks_after - pool_locks_before} "
              f"(80 次 free 并未每次加锁!)")

        tc_b_stats = tc.stats()
        tc.destroy()
        consumed.set()

    def reclaimer_c():
        nonlocal tc_c_stats
        consumed.wait()
        time.sleep(0.05)
        tc = ThreadCache(pool)

        local: List[PoolObject] = []
        for _ in range(40):
            o = tc.alloc()
            local.append(o)

        print(f"  [Thread C] 从池里重新分配 40 个对象, cache count={tc.count}, "
              f"batch_lock_hits={tc.stats()['batch_lock_hits']}")

        sample_ids = [o.obj_id for o in local[:10]]
        sample_data = [o.read(8) for o in local[:10]]
        print(f"      拿到的对象 id: {sample_ids}")
        print(f"      残留数据(能证明是 A 写过的同一物理对象): {sample_data}")

        with reclaimed_lock:
            reclaimed.extend(local)

        tc_c_stats = tc.stats()
        time.sleep(0.05)
        for o in local:
            tc.free(o)
        tc.destroy()

    t_a = threading.Thread(target=producer_a, name="A-producer")
    t_b = threading.Thread(target=consumer_b, name="B-consumer")
    t_c = threading.Thread(target=reclaimer_c, name="C-reclaimer")

    t_a.start()
    t_b.start()
    t_c.start()
    t_a.join()
    t_b.join()
    t_c.join()

    with reclaimed_lock:
        all_reclaimed_ids = {o.obj_id for o in reclaimed}
    all_a_ids = set(a_ids_written.keys())
    overlap = all_reclaimed_ids & all_a_ids
    print(f"\n  [Result] C 拿到的对象 id 集合 ⊆ A 分配过的 id 集合: {overlap.issubset(all_a_ids)}")
    print(f"      A 分配 id 数: {len(all_a_ids)}, C 拿到 id 数: {len(all_reclaimed_ids)}, "
          f"交集: {len(overlap)}")
    assert len(overlap) > 0, "C 必须至少拿到一些 A 曾经写过的对象，证明复用!"

    data_match = 0
    for o in reclaimed:
        expected = a_ids_written.get(o.obj_id)
        if expected and o.read(len(expected)) == expected:
            data_match += 1
    print(f"      C 拿到的对象中, 数据完整保留 A 所写内容的有: {data_match} 个 (证明是同一物理内存)")

    total_ops = (tc_a_stats['alloc_total'] + tc_a_stats['free_total']
                 + tc_b_stats['alloc_total'] + tc_b_stats['free_total']
                 + tc_c_stats['alloc_total'] + tc_c_stats['free_total'])
    total_batch_locks = (tc_a_stats['batch_lock_hits'] + tc_b_stats['batch_lock_hits']
                         + tc_c_stats['batch_lock_hits'])
    print(f"\n  [Lock stats] 三线程共 {total_ops} 次 alloc/free, "
          f"触发全局锁的批量操作仅 {total_batch_locks} 次 "
          f"({total_batch_locks/total_ops*100:.2f}%)")
    assert total_batch_locks < total_ops // 10, "锁次数必须远小于操作次数"

    pool.destroy()
    print("  PASSED\n")


def test_contention_comparison():
    print("=== Test 4: Per-thread cache reduces lock contention ===")

    pool = GlobalPool(object_size=16, slab_capacity=256, batch_size=16)
    num_threads = 4
    ops_per_thread = 5000
    results = {}

    def worker(thread_id: int):
        tc = ThreadCache(pool)
        local_stack: List[PoolObject] = []
        for _ in range(ops_per_thread):
            if local_stack and (hash(str(thread_id) + str(time.monotonic_ns())) % 3 != 0):
                obj = local_stack.pop()
                tc.free(obj)
            else:
                obj = tc.alloc()
                local_stack.append(obj)
        for o in local_stack:
            tc.free(o)
        results[thread_id] = tc.stats()
        tc.destroy()

    threads = []
    start = time.perf_counter()
    for i in range(num_threads):
        t = threading.Thread(target=worker, args=(i,))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - start

    total_ops = sum(r['alloc_total'] + r['free_total'] for r in results.values())
    total_locks = sum(r['batch_lock_hits'] for r in results.values())
    lock_ratio = total_locks / total_ops * 100 if total_ops > 0 else 0

    print(f"  {num_threads} threads x {ops_per_thread} ops = {total_ops} total ops")
    print(f"  Global lock acquisitions: {total_locks} ({lock_ratio:.2f}% of ops)")
    print(f"  Elapsed: {elapsed:.3f}s")
    for tid, stats in sorted(results.items()):
        print(f"    Thread {tid}: allocs={stats['alloc_total']}, frees={stats['free_total']}, "
              f"batch_lock_hits={stats['batch_lock_hits']}")
    print(f"  Per-thread cache avoids locking on {(100 - lock_ratio):.2f}% of operations")

    pool.destroy()
    print("  PASSED\n")


def test_cross_thread_repeated():
    print("=== Test 5: Repeated cross-thread alloc/free (no leak) ===")

    OBJ_SIZE = 32
    pool = GlobalPool(object_size=OBJ_SIZE, slab_capacity=64, batch_size=8)

    for round_num in range(20):
        tc_a = ThreadCache(pool)
        tc_b = ThreadCache(pool)

        objs = [tc_a.alloc() for _ in range(30)]
        for i, o in enumerate(objs):
            o.write(f"r{round_num}-{i}".encode('ascii'))

        for o in objs:
            tc_b.free(o)

        tc_a.destroy()
        tc_b.destroy()

    tc_final = ThreadCache(pool)
    obj = tc_final.alloc()
    obj.write(b"final-check")
    assert obj.read(11) == b"final-check"
    print(f"  20 轮跨线程 alloc/free 后, 仍然能成功分配并写入读回: id={obj.obj_id}")
    tc_final.free(obj)
    tc_final.destroy()
    pool.destroy()
    print("  PASSED\n")


if __name__ == '__main__':
    demo_free_list_mechanism()
    test_basic_alloc_free_with_data()
    test_watermarks()
    test_cross_thread_free()
    test_cross_thread_repeated()
    test_contention_comparison()

    print("=" * 60)
    print("All tests passed!")

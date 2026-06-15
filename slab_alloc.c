#include "slab_alloc.h"
#include <stdlib.h>

static size_t align_up(size_t val, size_t align) {
    return (val + align - 1) & ~(align - 1);
}

void slab_global_init(GlobalPool *pool, size_t object_size,
                      size_t slab_capacity, size_t batch_size) {
    if (object_size < sizeof(void *))
        object_size = sizeof(void *);
    pool->object_size = align_up(object_size, sizeof(void *));
    pool->slab_capacity = slab_capacity;
    pool->batch_size = batch_size;
    pool->central_free = NULL;
    pool->central_count = 0;
    pool->slabs = NULL;
    InitializeCriticalSection(&pool->lock);
}

static int create_slab(GlobalPool *pool) {
    size_t total = pool->object_size * pool->slab_capacity;
    void *mem = _aligned_malloc(total, sizeof(void *));
    if (!mem) return 0;

    SlabNode *node = (SlabNode *)malloc(sizeof(SlabNode));
    if (!node) { _aligned_free(mem); return 0; }
    node->memory = mem;
    node->next = pool->slabs;
    pool->slabs = node;

    char *p = (char *)mem;
    for (size_t i = 0; i < pool->slab_capacity; i++) {
        void **obj = (void **)p;
        *obj = (i + 1 < pool->slab_capacity) ? (p + pool->object_size) : NULL;
        p += pool->object_size;
    }

    pool->central_free = mem;
    pool->central_count = pool->slab_capacity;
    return 1;
}

void slab_global_destroy(GlobalPool *pool) {
    SlabNode *s = pool->slabs;
    while (s) {
        SlabNode *next = s->next;
        _aligned_free(s->memory);
        free(s);
        s = next;
    }
    DeleteCriticalSection(&pool->lock);
}

ThreadCache *slab_thread_cache_create(GlobalPool *pool) {
    ThreadCache *tc = (ThreadCache *)calloc(1, sizeof(ThreadCache));
    if (!tc) return NULL;
    tc->pool = pool;
    tc->free_list = NULL;
    tc->count = 0;
    tc->low_watermark = pool->batch_size;
    tc->high_watermark = pool->batch_size * 4;
    return tc;
}

void slab_thread_cache_destroy(ThreadCache *tc) {
    if (!tc) return;
    GlobalPool *pool = tc->pool;

    if (tc->free_list && tc->count > 0) {
        EnterCriticalSection(&pool->lock);

        void *tail = tc->free_list;
        size_t n = 1;
        while (*(void **)tail) {
            tail = *(void **)tail;
            n++;
        }
        *(void **)tail = pool->central_free;
        pool->central_free = tc->free_list;
        pool->central_count += n;

        LeaveCriticalSection(&pool->lock);
    }

    free(tc);
}

static size_t central_fetch(GlobalPool *pool, size_t count, void **out_head) {
    EnterCriticalSection(&pool->lock);

    if (pool->central_count == 0) {
        if (!create_slab(pool)) {
            LeaveCriticalSection(&pool->lock);
            *out_head = NULL;
            return 0;
        }
    }

    void *list = NULL;
    size_t fetched = 0;
    while (fetched < count && pool->central_free) {
        void *obj = pool->central_free;
        pool->central_free = *(void **)obj;
        *(void **)obj = list;
        list = obj;
        fetched++;
    }
    pool->central_count -= fetched;

    LeaveCriticalSection(&pool->lock);

    *out_head = list;
    return fetched;
}

static void central_return(GlobalPool *pool, void *list, size_t count) {
    if (!list || count == 0) return;

    void *tail = list;
    while (*(void **)tail)
        tail = *(void **)tail;

    EnterCriticalSection(&pool->lock);
    *(void **)tail = pool->central_free;
    pool->central_free = list;
    pool->central_count += count;
    LeaveCriticalSection(&pool->lock);
}

void *slab_alloc(ThreadCache *tc) {
    if (tc->free_list) {
        void *obj = tc->free_list;
        tc->free_list = *(void **)obj;
        tc->count--;
        return obj;
    }

    void *list;
    size_t fetched = central_fetch(tc->pool, tc->low_watermark, &list);
    if (fetched == 0) return NULL;

    void *obj = list;
    tc->free_list = *(void **)obj;
    tc->count = fetched - 1;
    return obj;
}

void slab_free(ThreadCache *tc, void *ptr) {
    if (!ptr) return;

    *(void **)ptr = tc->free_list;
    tc->free_list = ptr;
    tc->count++;

    if (tc->count > tc->high_watermark) {
        size_t return_count = tc->count - tc->low_watermark;
        void *return_list = tc->free_list;
        void *tail = return_list;
        for (size_t i = 1; i < return_count; i++)
            tail = *(void **)tail;
        tc->free_list = *(void **)tail;
        *(void **)tail = NULL;
        tc->count -= return_count;

        central_return(tc->pool, return_list, return_count);
    }
}

size_t slab_cache_count(ThreadCache *tc) {
    size_t n = 0;
    void *p = tc->free_list;
    while (p) {
        n++;
        p = *(void **)p;
    }
    return n;
}

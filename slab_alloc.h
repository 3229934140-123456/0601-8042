#ifndef SLAB_ALLOC_H
#define SLAB_ALLOC_H

#include <stddef.h>
#include <windows.h>

typedef struct SlabNode {
    void *memory;
    struct SlabNode *next;
} SlabNode;

typedef struct GlobalPool {
    SlabNode *slabs;
    void *central_free;
    size_t central_count;
    size_t object_size;
    size_t slab_capacity;
    size_t batch_size;
    CRITICAL_SECTION lock;
} GlobalPool;

typedef struct ThreadCache {
    void *free_list;
    size_t count;
    size_t low_watermark;
    size_t high_watermark;
    GlobalPool *pool;
} ThreadCache;

void        slab_global_init(GlobalPool *pool, size_t object_size,
                             size_t slab_capacity, size_t batch_size);
void        slab_global_destroy(GlobalPool *pool);

ThreadCache *slab_thread_cache_create(GlobalPool *pool);
void        slab_thread_cache_destroy(ThreadCache *tc);

void       *slab_alloc(ThreadCache *tc);
void        slab_free(ThreadCache *tc, void *ptr);

size_t      slab_cache_count(ThreadCache *tc);

#endif

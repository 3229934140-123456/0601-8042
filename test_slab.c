#include "slab_alloc.h"
#include <stdio.h>
#include <assert.h>

#define OBJ_SIZE    32
#define SLAB_CAP    64
#define BATCH       8

static void test_basic_alloc_free(void) {
    printf("=== Test 1: Basic alloc/free ===\n");

    GlobalPool pool;
    slab_global_init(&pool, OBJ_SIZE, SLAB_CAP, BATCH);

    ThreadCache *tc = slab_thread_cache_create(&pool);

    void *objs[SLAB_CAP];
    for (size_t i = 0; i < SLAB_CAP; i++) {
        objs[i] = slab_alloc(tc);
        assert(objs[i] != NULL);
    }

    printf("  Allocated %zu objects, cache count: %zu\n",
           (size_t)SLAB_CAP, slab_cache_count(tc));

    for (size_t i = 0; i < SLAB_CAP; i++) {
        slab_free(tc, objs[i]);
        objs[i] = NULL;
    }

    printf("  Freed all objects, cache count: %zu\n",
           slab_cache_count(tc));

    void *a = slab_alloc(tc);
    void *b = slab_alloc(tc);
    assert(a != NULL && b != NULL && a != b);
    printf("  Re-alloc works: a=%p, b=%p\n", a, b);

    slab_free(tc, a);
    slab_free(tc, b);

    slab_thread_cache_destroy(tc);
    slab_global_destroy(&pool);
    printf("  PASSED\n\n");
}

static void test_cache_watermarks(void) {
    printf("=== Test 2: Cache watermark batch return ===\n");

    GlobalPool pool;
    slab_global_init(&pool, OBJ_SIZE, SLAB_CAP, BATCH);

    ThreadCache *tc = slab_thread_cache_create(&pool);

    size_t total = 100;
    void *objs[100];
    for (size_t i = 0; i < total; i++)
        objs[i] = slab_alloc(tc);

    printf("  Allocated %zu objects, cache count: %zu\n",
           total, slab_cache_count(tc));

    for (size_t i = 0; i < total; i++)
        slab_free(tc, objs[i]);

    size_t cached = slab_cache_count(tc);
    printf("  After free, cache count: %zu (high_watermark=%zu)\n",
           cached, tc->high_watermark);
    assert(cached <= tc->high_watermark);

    slab_thread_cache_destroy(tc);
    slab_global_destroy(&pool);
    printf("  PASSED\n\n");
}

typedef struct {
    GlobalPool *pool;
    void      **objects;
    size_t      count;
    HANDLE      produced;
    HANDLE      consumed;
} CrossThreadCtx;

static DWORD WINAPI producer_proc(LPVOID param) {
    CrossThreadCtx *ctx = (CrossThreadCtx *)param;
    ThreadCache *tc = slab_thread_cache_create(ctx->pool);

    for (size_t i = 0; i < ctx->count; i++)
        ctx->objects[i] = slab_alloc(tc);

    printf("  [Producer] Allocated %zu objects, cache count: %zu\n",
           ctx->count, slab_cache_count(tc));

    SetEvent(ctx->produced);
    WaitForSingleObject(ctx->consumed, INFINITE);

    printf("  [Producer] After consumer freed, cache count: %zu\n",
           slab_cache_count(tc));

    slab_thread_cache_destroy(tc);
    return 0;
}

static DWORD WINAPI consumer_proc(LPVOID param) {
    CrossThreadCtx *ctx = (CrossThreadCtx *)param;
    ThreadCache *tc = slab_thread_cache_create(ctx->pool);

    WaitForSingleObject(ctx->produced, INFINITE);

    printf("  [Consumer] About to free %zu objects allocated by producer\n",
           ctx->count);

    for (size_t i = 0; i < ctx->count; i++)
        slab_free(tc, ctx->objects[i]);

    printf("  [Consumer] Freed all, local cache count: %zu (high_watermark=%zu)\n",
           slab_cache_count(tc), tc->high_watermark);

    slab_thread_cache_destroy(tc);
    SetEvent(ctx->consumed);
    return 0;
}

static void test_cross_thread_free(void) {
    printf("=== Test 3: Cross-thread free (A allocates, B frees) ===\n");

    GlobalPool pool;
    slab_global_init(&pool, OBJ_SIZE, SLAB_CAP, BATCH);

    size_t count = 50;
    void **objects = (void **)malloc(count * sizeof(void *));

    CrossThreadCtx ctx;
    ctx.pool = &pool;
    ctx.objects = objects;
    ctx.count = count;
    ctx.produced = CreateEvent(NULL, TRUE, FALSE, NULL);
    ctx.consumed = CreateEvent(NULL, TRUE, FALSE, NULL);

    HANDLE h_prod = CreateThread(NULL, 0, producer_proc, &ctx, 0, NULL);
    HANDLE h_cons = CreateThread(NULL, 0, consumer_proc, &ctx, 0, NULL);

    WaitForSingleObject(h_prod, INFINITE);
    WaitForSingleObject(h_cons, INFINITE);

    CloseHandle(h_prod);
    CloseHandle(h_cons);
    CloseHandle(ctx.produced);
    CloseHandle(ctx.consumed);
    free(objects);

    slab_global_destroy(&pool);
    printf("  PASSED\n\n");
}

static void test_cross_thread_repeated(void) {
    printf("=== Test 4: Repeated cross-thread alloc/free ===\n");

    GlobalPool pool;
    slab_global_init(&pool, OBJ_SIZE, SLAB_CAP, BATCH);

    size_t rounds = 20;
    size_t per_round = 30;

    for (size_t r = 0; r < rounds; r++) {
        ThreadCache *tc_a = slab_thread_cache_create(&pool);
        ThreadCache *tc_b = slab_thread_cache_create(&pool);

        void *objs[30];
        for (size_t i = 0; i < per_round; i++)
            objs[i] = slab_alloc(tc_a);

        for (size_t i = 0; i < per_round; i++)
            slab_free(tc_b, objs[i]);

        slab_thread_cache_destroy(tc_a);
        slab_thread_cache_destroy(tc_b);
    }

    printf("  Completed %zu rounds of cross-thread alloc/free\n", rounds);

    ThreadCache *tc_final = slab_thread_cache_create(&pool);
    void *obj = slab_alloc(tc_final);
    assert(obj != NULL);
    printf("  Post-stress alloc still works: %p\n", obj);
    slab_free(tc_final, obj);
    slab_thread_cache_destroy(tc_final);

    slab_global_destroy(&pool);
    printf("  PASSED\n\n");
}

int main(void) {
    test_basic_alloc_free();
    test_cache_watermarks();
    test_cross_thread_free();
    test_cross_thread_repeated();

    printf("All tests passed!\n");
    return 0;
}

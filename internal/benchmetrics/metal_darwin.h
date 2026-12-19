// Shared by the two decoder benchmark processes. Sample after each run,
// outside the timed interval. File-backed Metal buffers can overlap RSS.
#import <Metal/Metal.h>

static uint64_t benchmark_metal_allocated_bytes(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        uint64_t bytes = [device currentAllocatedSize];
        [device release];
        return bytes;
    }
}

// Average power of the CPU, GPU, Neural Engine and memory from the chip's energy counters, without root: power SECONDS [COUNT]
// clang -O2 -framework CoreFoundation -o power power.c -lIOReport
#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>
#include <unistd.h>
typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef, CFMutableDictionaryRef, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t);
static double now(void) { mach_timebase_info_data_t t; mach_timebase_info(&t); return mach_absolute_time() * (double)t.numer / t.denom / 1e9; }
int main(int argc, char **argv) {
  double seconds = argc > 1 ? atof(argv[1]) : 10; int count = argc > 2 ? atoi(argv[2]) : 1, verbose = argc > 3;
  CFMutableDictionaryRef channels = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0), subscribed = NULL;
  if (!channels) { fprintf(stderr, "no energy counters\n"); return 1; }
  IOReportSubscriptionRef sub = IOReportCreateSubscription(NULL, channels, &subscribed, 0, NULL);
  if (!sub) { fprintf(stderr, "no subscription\n"); return 1; }
  printf("cpu_w,gpu_w,ane_w,dram_w,total_w\n");
  CFDictionaryRef a = IOReportCreateSamples(sub, subscribed, NULL); double t0 = now();
  for (int n = 0; n < count; n++) {
    usleep((useconds_t)(seconds * 1e6));
    CFDictionaryRef b = IOReportCreateSamples(sub, subscribed, NULL); double t1 = now();
    CFDictionaryRef d = IOReportCreateSamplesDelta(a, b, NULL); CFArrayRef list = CFDictionaryGetValue(d, CFSTR("IOReportChannels"));
    double cpu = 0, gpu = 0, ane = 0, dram = 0;
    for (CFIndex i = 0; i < CFArrayGetCount(list); i++) {
      CFDictionaryRef c = CFArrayGetValueAtIndex(list, i); char name[128] = "", unit[32] = "";
      CFStringRef s = IOReportChannelGetChannelName(c), u = IOReportChannelGetUnitLabel(c);
      if (s) CFStringGetCString(s, name, sizeof name, kCFStringEncodingUTF8);
      if (u) CFStringGetCString(u, unit, sizeof unit, kCFStringEncodingUTF8);
      double j = IOReportSimpleGetIntegerValue(c, 0); j /= strstr(unit, "mJ") ? 1e3 : strstr(unit, "uJ") ? 1e6 : 1e9;
      double w = j / (t1 - t0);
      if (verbose && w > 0.0005) printf("#  %-28s %8.3f W (%s)\n", name, w, unit);
      if (!strcmp(name, "CPU Energy")) cpu += w; else if (!strcmp(name, "GPU Energy")) gpu += w;
      else if (!strncmp(name, "ANE", 3)) ane += w; else if (!strncmp(name, "DRAM", 4)) dram += w;
    }
    printf("%.3f,%.3f,%.3f,%.3f,%.3f\n", cpu, gpu, ane, dram, cpu + gpu + ane + dram); fflush(stdout);
    CFRelease(d); CFRelease(a); a = b; t0 = t1;
  }
}

// How long the chip's shared logic (SOC) and memory (DCS) spent in each clock state, and which unit asked for it, without root: clocks SECONDS
// clang -O2 -framework CoreFoundation -o clocks clocks.c -lIOReport
#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
extern void IOReportMergeChannels(CFMutableDictionaryRef, CFMutableDictionaryRef, CFTypeRef);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef, CFMutableDictionaryRef, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef), IOReportChannelGetSubGroup(CFDictionaryRef), IOReportStateGetNameForIndex(CFDictionaryRef, int32_t);
extern int32_t IOReportStateGetCount(CFDictionaryRef);
extern int64_t IOReportStateGetResidency(CFDictionaryRef, int32_t);
static const char *text(CFStringRef s, char *b) { b[0] = 0; if (s) CFStringGetCString(s, b, 128, kCFStringEncodingUTF8); return b; }
int main(int argc, char **argv) {
  CFMutableDictionaryRef c = IOReportCopyChannelsInGroup(CFSTR("SoC Stats"), CFSTR("Events"), 0, 0, 0), more, got = NULL;
  CFStringRef floors[] = {CFSTR("SOC Floor"), CFSTR("DCS Floor")};
  for (int i = 0; i < 2; i++) if ((more = IOReportCopyChannelsInGroup(CFSTR("PMP"), floors[i], 0, 0, 0))) IOReportMergeChannels(c, more, NULL);
  IOReportSubscriptionRef sub = IOReportCreateSubscription(NULL, c, &got, 0, NULL); if (!sub) return 1;
  CFDictionaryRef a = IOReportCreateSamples(sub, got, NULL); usleep((useconds_t)(1e6 * (argc > 1 ? atof(argv[1]) : 10))); CFDictionaryRef d = IOReportCreateSamplesDelta(a, IOReportCreateSamples(sub, got, NULL), NULL);
  CFArrayRef list = CFDictionaryGetValue(d, CFSTR("IOReportChannels")); char name[128], group[128], state[128];
  for (CFIndex i = 0; i < CFArrayGetCount(list); i++) {
    CFDictionaryRef ch = CFArrayGetValueAtIndex(list, i); text(IOReportChannelGetChannelName(ch), name); text(IOReportChannelGetSubGroup(ch), group);
    int events = !strcmp(group, "Events"), n = IOReportStateGetCount(ch); double total = 0;
    if (events ? strncmp(name, "SOC_V", 5) && strncmp(name, "DCS_F", 5) : strcmp(name, "PACC0") && strcmp(name, "EACC0") && strcmp(name, "ANE0")) continue;
    for (int k = 0; k < n; k++) total += IOReportStateGetResidency(ch, k);
    printf("%-10s %-9s", events ? "clock" : group, name);
    for (int k = 0; k < n; k++) { double p = total ? 100 * IOReportStateGetResidency(ch, k) / total : 0; if (p >= 0.5) printf("  %s %.0f%%", text(IOReportStateGetNameForIndex(ch, k), state), p); }
    printf("\n");
  }
}

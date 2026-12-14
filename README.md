# Dual-NPU request-time ACLGraph check for vLLM-Omni #11627

On December 14, 2026, an instrumented MiniCPM-o 4.5 duplex deployment on two Ascend NPUs passed the controlled request-time cache-miss test. The probe removed one cached entry in a selected PIECEWISE wrapper while serving a real request. The stock wrapper captured a replacement graph and replayed that same graph. The report preserves the worker, wrapper, descriptor and graph identifiers needed to verify the sequence. Host paths and client session identifiers were omitted.

Both observation requests and both requests in the injection run completed with 5.2 seconds of 24 kHz PCM audio. The final health check returned HTTP 200. The trace confirms one induced miss. It gives no estimate of how often a miss occurs naturally.

`audio/question.wav` matches the shipped probe input. The two output WAV lengths, format and PCM byte counts match the recorded responses. The downloaded filenames do not identify whether the files came from the observation or injection phase. Use the report and trace for run-phase attribution. Exact software commits for this hardware run are not recorded in this bundle.

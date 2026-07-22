# Table 1 results (device: mps, torch 2.8.0)

| Backbone | Source res | work_size | Model load (s) | Depth fps | Full pipeline fps |
|----------|-----------|-----------|----------------|-----------|-------------------|
| Small | 640x360 | 384 | 1.0 | 33.1 | 8.3 |
| Small | 640x360 | native | 0.9 | 28.6 | 5.7 |
| Base | 640x360 | 384 | 0.9 | 13.9 | 6.1 |
| Base | 640x360 | native | 0.7 | 14.0 | 6.0 |
| Large | 640x360 | 384 | 27.0 | 3.2 | 2.6 |
| Small | 1280x720 | 720 | 0.7 | 10.1 | 2.0 |
| Base | 1280x720 | 720 | 0.8 | 3.6 | 1.5 |
| Large | 1280x720 | 720 | 1.7 | 0.9 | 0.7 |

Per-eye viewing transform (zoom+fisheye) overhead at small/1280x720/ws=720: -15.7% throughput reduction (1.7 -> 2.0 fps).

Steady state over 18 frames after 3 warm-up frames. 'Full pipeline' = depth + DIBR warp + Telea inpaint + SBS assembly (excludes encode/mux).

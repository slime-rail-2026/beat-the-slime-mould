# beat-the-slime-mould — entry

Recipe (`entry.py`, run as `python entry.py city.json network.json`):

1. **Peak core**: Delaunay triangulation over the up-to-50 peaks, then a multi-start randomized
   greedy edge deletion (6 starts, fixed seed 12345, top-3 candidates by least mean-detour rise per km)
   plus a 1-for-1 swap local search, while the graph stays 2-edge-connected over all peaks and the
   mean peak-to-peak detour stays <= 1.30x straight-line distance.
2. **Connected coverage greedy**: candidate edges = Delaunay edges (<=2 km) of up to 1200
   densest population cells (>=0.7 km apart); repeatedly add the reachable edge with the highest
   newly-covered people per km (edges touching a core edge within 0.55 km are spliced into that
   core edge; new anchors activate their neighbours) until 77% of people are within 1 km of track.
3. Optional prune pass: drop non-core edges while coverage >= 77% and peaks stay 2-edge-connected.

Practice score: **72.7** (blob baseline 129.5). Per city: berlin 48.2, madrid 65.4, seoul 59.4,
vienna 71.6, warsaw 118.9. Runs in ~40 s per city, deterministic, numpy/scipy/networkx only.

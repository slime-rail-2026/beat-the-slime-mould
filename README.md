# beat-the-slime-mould — entry

Recipe (`entry.py`, run as `python entry.py city.json network.json`):

1. **Peak core**: Delaunay triangulation over the up-to-50 peaks, then greedy edge deletion
   (least mean-detour rise per km saved first) while the graph stays 2-edge-connected over all
   peaks and the mean peak-to-peak detour stays <= 1.25x straight-line distance.
2. **Connected coverage greedy**: candidate edges = Delaunay edges (<=2 km) of up to 1200
   densest population cells (>=0.7 km apart); repeatedly add the reachable edge with the highest
   newly-covered people per km (edges touching a core edge within 0.55 km are spliced into that
   core edge; new anchors activate their neighbours) until 80% of people are within 1 km of track.
3. Optional prune pass: drop non-core edges while coverage >= 80% and peaks stay 2-edge-connected.

Practice score: **79.6** (blob baseline 129.5). Per city: berlin 52.8, madrid 70.4, seoul 67.2,
vienna 80.5, warsaw 127.0. Runs in ~9 s per city, deterministic, numpy/scipy/networkx only.

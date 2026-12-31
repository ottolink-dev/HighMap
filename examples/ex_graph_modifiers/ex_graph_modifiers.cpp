#include "highmap.hpp"

int main(void)
{
  // build a graph with junctions and displaced intermediate vertices
  hmap::Graph g;
  g.push_back(hmap::Point(0.10f, 0.90f, 1.00f)); // 0: headwater A
  g.push_back(hmap::Point(0.24f, 0.78f, 0.88f)); // 1: displaced midpoint
  g.push_back(hmap::Point(0.32f, 0.68f, 0.76f)); // 2
  g.push_back(hmap::Point(0.42f, 0.60f, 0.68f)); // 3: displaced midpoint
  g.push_back(hmap::Point(0.50f, 0.50f, 0.60f)); // 4: confluence
  g.push_back(hmap::Point(0.90f, 0.90f, 0.90f)); // 5: headwater B
  g.push_back(hmap::Point(0.76f, 0.82f, 0.82f)); // 6: displaced midpoint
  g.push_back(hmap::Point(0.68f, 0.68f, 0.74f)); // 7
  g.push_back(hmap::Point(0.58f, 0.60f, 0.67f)); // 8: displaced midpoint
  g.push_back(hmap::Point(0.46f, 0.38f, 0.42f)); // 9: displaced midpoint
  g.push_back(hmap::Point(0.54f, 0.25f, 0.24f)); // 10
  g.push_back(hmap::Point(0.48f, 0.16f, 0.12f)); // 11: displaced midpoint
  g.push_back(hmap::Point(0.50f, 0.08f, 0.00f)); // 12: outlet

  g.add_edge(0, 1);
  g.add_edge(1, 2);
  g.add_edge(2, 3);
  g.add_edge(3, 4);
  g.add_edge(5, 6);
  g.add_edge(6, 7);
  g.add_edge(7, 8);
  g.add_edge(8, 4);
  g.add_edge(4, 9);
  g.add_edge(9, 10);
  g.add_edge(10, 11);
  g.add_edge(11, 12);

  g.to_png("ex_graph_modifiers_input.png");

  hmap::bezier(g, 0.3f, 8).to_png("ex_graph_modifiers_bezier.png");
  hmap::bezier_round(g, 0.3f, 8).to_png("ex_graph_modifiers_bezier_round.png");
  hmap::bspline(g, 8).to_png("ex_graph_modifiers_bspline.png");
  hmap::catmullrom(g, 8).to_png("ex_graph_modifiers_catmullrom.png");
  hmap::decimate_vw(g, 3).to_png("ex_graph_modifiers_decimate_vw.png");
  hmap::fractalize(g, 3, 1, 0.15f).to_png("ex_graph_modifiers_fractalize.png");
  hmap::meanderize(g, 0.2f, 0.1f, 1, 1, 6)
      .to_png("ex_graph_modifiers_meanderize.png");
  hmap::smooth(g, 2, 0.5f, 0.2f).to_png("ex_graph_modifiers_smooth.png");
  hmap::squiggle(g, 3, 1, 0.3f).to_png("ex_graph_modifiers_squiggle.png");

  return 0;
}

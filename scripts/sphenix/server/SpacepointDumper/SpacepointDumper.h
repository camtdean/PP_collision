// SpacepointDumper: per event, the TPC clusters as TPCpp-10M stores them (E = cluster ADC, x, y, z in cm) with the
// truth of the particle that deposited most of each cluster's energy, the truth PV and sPHENIX's reconstructed
// vertices (SvtxVertexMap), into the tree "spacepoints" (one entry per event); read by spacepoints_to_dataset.py.
// With the poly seeder also its TPC-only vertices (Tpc_PolyTrackVertexer, no silicon) and the tracks they are made of,
// each at its closest point to the z axis; empty in a release without it.
// The clusters are taken where the module is registered, the vertices when the event ends: with the poly seeder,
// register it before the seeding, which replaces the TPC clusters by those on its own tracks.
#ifndef SPACEPOINTDUMPER_H
#define SPACEPOINTDUMPER_H

#include <fun4all/SubsysReco.h>

#include <memory>
#include <string>
#include <vector>

class SvtxEvalStack;
class TFile;
class TTree;

class SpacepointDumper : public SubsysReco
{
 public:
  explicit SpacepointDumper(const std::string &name = "SpacepointDumper", const std::string &output = "spacepoints.root");
  ~SpacepointDumper() override;

  int InitRun(PHCompositeNode *topNode) override;
  int process_event(PHCompositeNode *topNode) override;
  int ResetEvent(PHCompositeNode *topNode) override;
  int End(PHCompositeNode *topNode) override;

  void SetVertexMapName(const std::string &name) { m_vertex_map_name = name; }
  // a progress line every n events (0: none)
  void SetPrintEvery(int n) { m_print_every = n; }

 private:
  void clear();
  void add_tpc_vertices(PHCompositeNode *topNode);
  void add_tpc_tracks(PHCompositeNode *topNode);

  std::string m_output;
  std::string m_vertex_map_name = "SvtxVertexMap";
  int m_print_every = 10;
  std::unique_ptr<SvtxEvalStack> m_eval;
  TFile *m_file = nullptr;
  TTree *m_tree = nullptr;

  // event
  int m_event = 0;
  bool m_has_clusters = false;  // process_event ran for the current event
  float m_truth_pv[3] = {};
  std::vector<float> m_reco_x, m_reco_y, m_reco_z, m_reco_cov;
  std::vector<int> m_reco_ntracks;
  std::vector<float> m_tpc_x, m_tpc_y, m_tpc_z;  // TPC-only vertices
  std::vector<int> m_tpc_ntracks;
  // TPC-only tracks
  std::vector<float> m_trk_x, m_trk_y, m_trk_z, m_trk_px, m_trk_py, m_trk_pz, m_trk_charge, m_trk_chi2, m_trk_ndf;
  std::vector<int> m_trk_nclusters;
  // clusters
  std::vector<float> m_adc, m_x, m_y, m_z, m_px, m_py, m_pz, m_e, m_vtx_x, m_vtx_y, m_vtx_z, m_charge;
  std::vector<int> m_layer, m_track_id, m_parent_id, m_pid;
};

#endif

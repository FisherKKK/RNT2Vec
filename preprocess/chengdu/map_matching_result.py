import numpy as np
import osmnx as ox
import os
import pickle
import yaml
import sys
from shapely.geometry import LineString
from itertools import groupby
from tqdm import tqdm
from fmm import (
    Network,
    NetworkGraph,
    FastMapMatch,
    FastMapMatchConfig,
    UBODT,
    UBODTGenAlgorithm,
)

with open("../../config.yaml", "r") as f:
    config = yaml.safe_load(f)


def remove_consecutive_duplicates(seq):
    return [key for key, group in groupby(seq)]


def get_train(tran_src_id):
    train_src_pkl_file = "train_src_{}.pkl".format(tran_src_id)
    print("Loading train_src from {}...".format(train_src_pkl_file))
    with open(train_src_pkl_file, "rb") as f:
        train_src = pickle.load(f)
    print("The total count of train_src is:", len(train_src))
    return train_src


def save_graph_shapefile_directional(G, filepath=None, encoding="utf-8"):
    # default filepath if none was provided
    if filepath is None:
        filepath = os.path.join(ox.settings.data_folder, "graph_shapefile")
    # if save folder does not already exist, create it (shapefiles
    # get saved as set of files)
    if not filepath == "" and not os.path.exists(filepath):
        os.makedirs(filepath)
    filepath_nodes = os.path.join(filepath, "nodes.shp")
    filepath_edges = os.path.join(filepath, "edges.shp")
    # convert undirected graph to gdfs and stringify non-numeric columns
    gdf_nodes, gdf_edges = ox.utils_graph.graph_to_gdfs(G)
    gdf_nodes = ox.io._stringify_nonnumeric_cols(gdf_nodes)
    gdf_edges = ox.io._stringify_nonnumeric_cols(gdf_edges)
    # We need an unique ID for each edge
    gdf_edges["fid"] = np.arange(0, gdf_edges.shape[0], dtype="int")
    # save the nodes and edges as separate ESRI shapefiles
    gdf_nodes.to_file(filepath_nodes, encoding=encoding)
    gdf_edges.to_file(filepath_edges, encoding=encoding)


def run_map_matching(trips, fmm_config):
    matched_path_src = []
    for i in range(len(trips)):
        trip = trips[i]
        wkt = str(LineString(trip))
        result = model.match_wkt(wkt, fmm_config)
        opath = remove_consecutive_duplicates(list(result.opath))
        # 最后统一处理
        if len(opath) < 1:
            return []
        matched_path_src.append(opath)
    return matched_path_src


def get_map_maptching_result(trips, fmm_config):
    result_src = []
    print(f"map matching {len(trips)} trips...")
    for i in tqdm(range(0, len(trips), 20)):
        matched_path_src = run_map_matching(trips[i : i + 20], fmm_config)
        if len(matched_path_src) == 20:
            result_src.extend(matched_path_src)
        if len(result_src) % 50000 == 0:
            print(f"finish {len(result_src)} trips...")
    print(f"finish {len(result_src)} trips...")
    return result_src


train_src_id = sys.argv[1]
train_src = get_train(train_src_id)
city = config["dataset"]
pkl_file = "{}_osm.pkl".format(city)
if os.path.exists(pkl_file):
    with open(pkl_file, "rb") as f:
        G = pickle.load(f)
graph_shapefile = "{}_network".format(city)
if not os.path.exists("{}/edges.shp".format(graph_shapefile)):
    save_graph_shapefile_directional(G, filepath="./{}_network".format(city))
network = Network("{}/edges.shp".format(graph_shapefile), "fid", "u", "v")
print("Nodes {} edges {}".format(network.get_node_count(), network.get_edge_count()))
graph = NetworkGraph(network)
### Precompute an UBODT table
# Can be skipped if you already generated an ubodt file
ubodt_gen = UBODTGenAlgorithm(network, graph)
if os.path.exists("{}/ubodt.txt".format(graph_shapefile)):
    ### Read UBODT
    ubodt = UBODT.read_ubodt_csv("{}/ubodt.txt".format(graph_shapefile))
else:
    status = ubodt_gen.generate_ubodt(
        "{}/ubodt.txt".format(graph_shapefile), 0.02, binary=False, use_omp=True
    )
    print(status)
### Create FMM model
model = FastMapMatch(network, graph, ubodt)
### Define map matching configurations
k = 8
radius = 0.003
gps_error = 0.005
fmm_config = FastMapMatchConfig(k, radius, gps_error)
# Processing and save
print("Run map matching.")

train_matching_src = get_map_maptching_result(train_src, fmm_config)

train_matching_src_pkl_file = "train_matching_src_{}.pkl".format(train_src_id)
with open(train_matching_src_pkl_file, "wb") as bf:
    pickle.dump(train_matching_src, bf)

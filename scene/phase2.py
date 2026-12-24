#
# Scene for phase 2 (TriangleModel + post-phase1 mesh).
#
# Loads cameras and a phase 1 mesh checkpoint into a TriangleModel.
#
# train_phase1_triangle.py reuses this same loader (see scene/phase1_triangle.py
# which re-exports from here).
#

import os
import random
import json
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.triangle_model import TriangleModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from utils.phase1_gof_mesh import (
    _write_trimesh_for_phase2,
    cull_mesh_with_dtu_alpha_masks,
    triangle_model_to_trimesh,
)


class Scene:

    triangles : TriangleModel

    def __init__(self, args : ModelParams, triangles : TriangleModel, init_opacity, set_sigma, load_iteration=None, shuffle=True, resolution_scales=[1.0]):
        self.model_path = args.model_path
        self.source_path = args.source_path
        self.loaded_iter = None
        self.triangles = triangles
        self.dtu_mask_mesh_export = (
            os.path.isdir(os.path.join(args.source_path, "sparse"))
            and os.path.isdir(os.path.join(args.source_path, "mask"))
        )

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        _train_scale = getattr(args, "train_scale", 0.0)
        if os.path.exists(os.path.join(args.source_path, "metadata.json")):
            print("Found metadata.json file, assuming multi scale Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Multi-scale"](args.source_path, args.white_background, args.eval, args.load_allres, _train_scale)
        elif os.path.exists(os.path.join(args.source_path, "sparse")):
            if getattr(args, "load_allres", False) or _train_scale > 0:
                print(f"Found sparse -> COLMAP MULTI-SCALE (train_scale={_train_scale}, test scales 1/2/4/8)")
                scene_info = sceneLoadTypeCallbacks["ColmapMultiScale"](args.source_path, args.images, args.eval, train_scale=_train_scale)
            else:
                scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval)
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval)
        else:
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply"), 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.seed(getattr(args, "camera_seed", 7))
            random.shuffle(scene_info.train_cameras)
            random.shuffle(scene_info.test_cameras)

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

        if self.loaded_iter:
            self.triangles.load_parameters(os.path.join(self.model_path,
                                                       "point_cloud",
                                                       "iteration_" + str(self.loaded_iter),
                                                       ))
        else:
            self.triangles.create_from_pcd(scene_info.point_cloud, init_opacity, set_sigma)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        print("Save model to: ", point_cloud_path)
        self.triangles.save_parameters(point_cloud_path)
        return os.path.join(point_cloud_path, 'point_cloud_state_dict.pt')

    def save_mesh(self, iteration, cull_dtu_masks=False):
        mesh_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration), "mesh.ply")
        if cull_dtu_masks and self.dtu_mask_mesh_export:
            mesh = triangle_model_to_trimesh(self.triangles)
            mesh = cull_mesh_with_dtu_alpha_masks(mesh, self.getTrainCameras(), dilation_radius=6)
            _write_trimesh_for_phase2(mesh, mesh_path)
            print(f"Save DTU mask-culled mesh to: {mesh_path}")
        else:
            self.triangles.save_mesh_ply(mesh_path)

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]

# -*- coding: utf-8 -*-
"""
Created on Thu May 29 12:00:03 2025

@author: Ryan.Larson

Takes test data and prepared specimen meshes, and creates the necessary job
folders and file structure to be uploaded to S3.
"""

from prepareScans import process_scans
# from automatic_quad_remeshing import quad_remesh_aligned_meshes
# from createModelsV2 import create_models
from define_test_setup_from_scan import create_models
import subprocess
import pandas as pd
import os
import shutil
import yaml
import argparse
import json
import tempfile

SETUP_CONFIG = "project_config.yaml"
# SETUP_CONFIG = "setup_config.yaml"

QUAD_REMESH_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quad_remesh_test_mesh.py")

def quad_mesh_path(test_mesh, quad_meshes_folder):
    """Path the quad-remeshed version of a test-specific mesh is saved to (same file name)."""
    return os.path.join(quad_meshes_folder, os.path.basename(test_mesh)).replace("\\", "/")

def mesh_for_job(test_mesh, quad_meshes_folder):
    """
    Use the quad mesh from quad_meshes_folder if one exists that is newer than the
    test-specific mesh (i.e. made from it in this run); otherwise the test-specific mesh.
    """
    if quad_meshes_folder:
        quad = quad_mesh_path(test_mesh, quad_meshes_folder)
        if os.path.isfile(quad) and os.path.getmtime(quad) >= os.path.getmtime(test_mesh):
            return quad
    return test_mesh

def manual_quad_remesh_pause():
    input("Pausing here to allow manual quad remeshing... Press Enter to continue")
    input("Press Enter to confirm that all test mesh files have had quad remesh applied to them.")

def auto_quad_remesh(test_data_filepath, blender_exe, quad_meshes_folder, target_count=50000, adaptive_size=50):
    """
    Quad remesh each test-specific mesh created by create_models() in Blender,
    one at a time, saving the result to quad_meshes_folder under the same file
    name (the test-specific mesh itself is not changed). Blender opens with the
    result for inspection; closing it moves on to the next mesh.
    Returns the list of meshes that failed.
    """
    if not quad_meshes_folder:
        raise KeyError(f"No quad mesh folder set. Add a 'quad_meshes_folder' line to {SETUP_CONFIG}, "
                       f"or use --quad-remesh manual.")
    os.makedirs(quad_meshes_folder, exist_ok=True)
    if not blender_exe:
        raise KeyError(f"No Blender executable set. Add a 'blender_executable' line to {SETUP_CONFIG}, "
                       f"or use --quad-remesh manual.")
    if not os.path.isfile(blender_exe):
        raise FileNotFoundError(f"Blender not found at {blender_exe}. Check 'blender_executable' in "
                                f"{SETUP_CONFIG}, or use --quad-remesh manual.")
    if not os.path.isfile(QUAD_REMESH_SCRIPT):
        raise FileNotFoundError(f"Missing {QUAD_REMESH_SCRIPT}")
    
    # Same rows create_models() processes
    df_test_data = pd.read_excel(test_data_filepath)
    meshes = [row["Test Specific Mesh File"] for _, row in df_test_data.iterrows()
              if row["Final Model"] != True and isinstance(row["Test Specific Mesh File"], str)]
    
    failed = []
    status_dir = tempfile.mkdtemp(prefix="quad_remesh_status_")
    for i, mesh_path in enumerate(meshes, 1):
        print(f"\n[Quad remesh {i}/{len(meshes)}] {os.path.basename(mesh_path)}")
        print("  Blender will open, remesh, and save the file. Inspect the result, then close Blender to continue.")
        status_path = os.path.join(status_dir, f"{i:03d}.json")
        out_path = quad_mesh_path(mesh_path, quad_meshes_folder)
        # Remove a quad mesh left from an earlier run so a failed remesh can't be mistaken for a new one
        if os.path.isfile(out_path):
            os.remove(out_path)
        subprocess.run([blender_exe, "--python", QUAD_REMESH_SCRIPT, "--",
                        mesh_path, out_path, status_path,
                        "--target-count", str(target_count), "--adaptive-size", str(adaptive_size)])
        try:
            with open(status_path) as f:
                status = json.load(f)
        except Exception:
            status = {"ok": False, "stage": "start", "message": "Blender closed without reporting a result"}
        if status.get("ok"):
            print(f"  OK: {status['log'].get('joined', {}).get('faces', '?')} faces written to {out_path}")
            for key in ("warning_print3d", "warning_folds"):
                if key in status.get("log", {}):
                    print(f"  WARNING: {key}: {status['log'][key]}")
        else:
            print(f"  FAILED at '{status.get('stage')}': {status.get('message')}")
            failed.append(mesh_path)
    return failed

def create_jobs(poisson, quad_remesh="auto", blender_exe=None):
    # # PCA align the raw scan meshes
    # raw_scans_folder = "G:/Shared drives/RockWell Shared/Rockwell Redesign Project/Strength + Performance/Flexural Stiffness Characterization/1 - Raw Scans"
    # aligned_scans_folder = "G:/Shared drives/RockWell Shared/Rockwell Redesign Project/Strength + Performance/Flexural Stiffness Characterization/2 - Aligned Scans"
    
    # print("\nProcessing raw scans - aligning them with PCA")
    # process_scans(raw_scans_folder, aligned_scans_folder)
    
    # # Quad remesh
    # quad_meshes_folder = "G:/Shared drives/RockWell Shared/Rockwell Redesign Project/Strength + Performance/Flexural Stiffness Characterization/3 - Quad Meshes"
    # blender_exe = "C:/Program Files/Blender Foundation/Blender 4.3/blender.exe"
    # quad_remesh_script_path = "C:/Users/Ryan.Larson.ROCKWELLINC/github/prepomax-optimization/determineMaterialProperties/modules/automatic_quad_remeshing.py"
    # # quad_remesh_aligned_meshes(aligned_scans_folder, quad_meshes_folder)
    # print("\nUsing quad remesher in Blender to prepare aligned meshes")
    # subprocess.run([blender_exe, "--background", "--python", quad_remesh_script_path])
    # print("Quad remesher processing complete\n")
    
    # # NOTE: Need to decide which of the quad mesh files are aligned correctly to match the test orientations
    # # Visualize the mesh files and accept them?
    # print("#"*60)
    # print("#"*60)
    # print("PAUSING HERE TO MANUALLY UPDATE test_data.xlsx with the files that give the correct orientation.")
    # print("#"*60)
    # print("#"*60)
    # input("\nPress ENTER when test_data.xlsx has been updated...")
    
    # # Create test-specific mesh files based on real test data
    # test_data_filepath = "G:/Shared drives/RockWell Shared/Rockwell Redesign Project/Strength + Performance/Flexural Stiffness Characterization/4 - Flexural Test Data/test_data.xlsx"
    # prepared_meshes_folder = "G:/Shared drives/RockWell Shared/Rockwell Redesign Project/Strength + Performance/Flexural Stiffness Characterization/5 - Flexural Test Meshes"
    
    # print("\nCreating test-specific mesh files based on real test data")
    # create_models(test_data_filepath, quad_meshes_folder, prepared_meshes_folder)
    
    # Load and validate setup filepaths
    try:
        with open(SETUP_CONFIG, 'r') as f:
            setup_config = yaml.safe_load(f)
    except Exception as e:
        raise Exception(f"Failed to parse setup config YAML: {e}")
    
    
    test_data_filepath = setup_config["test_data_filepath"]
    scanned_fixtures_folder = setup_config["scanned_fixtures_folder"]
    scanned_specimens_folder = setup_config["scanned_specimens_folder"]
    prepared_meshes_folder = setup_config["prepared_meshes_folder"]
    
    # test_data_filepath = "G:/Shared drives/RockWell Shared/Rockwell Redesign Project/Strength + Performance/Flexural Stiffness Characterization/4 - Flexural Test Data/test_data.xlsx"
    # scanned_fixtures_folder = "G:/Shared drives/RockWell Shared/Rockwell Redesign Project/Strength + Performance/Flexural Stiffness Characterization/1 - Raw Scans/Fixtures"
    # scanned_specimens_folder = "G:/Shared drives/RockWell Shared/Rockwell Redesign Project/Strength + Performance/Flexural Stiffness Characterization/1 - Raw Scans/Specimens"
    # prepared_meshes_folder = "G:/Shared drives/RockWell Shared/Rockwell Redesign Project/Strength + Performance/Flexural Stiffness Characterization/5 - Flexural Test Meshes"
    
    visualization=True
    create_models(test_data_filepath, scanned_fixtures_folder, scanned_specimens_folder, prepared_meshes_folder, visualization=visualization)
    
    if quad_remesh == "manual":
        manual_quad_remesh_pause()
    else:
        # Blender path comes from project_config.yaml unless overridden with --blender
        blender_exe = blender_exe or setup_config.get("blender_executable")
        failed = auto_quad_remesh(test_data_filepath, blender_exe, setup_config.get("quad_meshes_folder"))
        if failed:
            print("\nAutomatic quad remesh failed for these test meshes:")
            for f in failed:
                print(f"  {f}")
            print("Remesh them manually now, then continue. Save each one to the quad meshes folder "
                  f"({setup_config.get('quad_meshes_folder')}) with the same file name.")
            manual_quad_remesh_pause()
    
    
    # Create job folders with YAML config files and the test-specific meshes
    print("\nCreating job folders and necessary files")
    jobs_folder = setup_config["jobs_folder"]
    # jobs_folder = "G:/Shared drives/RockWell Shared/Rockwell Redesign Project/Strength + Performance/Flexural Stiffness Characterization/7 - Jobs"
    df_test_data = pd.read_excel(test_data_filepath)
    os.makedirs(jobs_folder, exist_ok=True)
    
    for index, row in df_test_data.iterrows():
        if row["Job Created"] == True:
            continue
        
        job_name = row["Job Name"]
        
        # Create a folder in jobs_folder
        job_folder = jobs_folder + "/" + job_name
        # job_folder = os.path.join(jobs_folder, job_name)
        os.makedirs(job_folder, exist_ok=True)
        
        # Place the correct test mesh in the folder
        test_mesh = row["Test Specific Mesh File"]
        test_mesh = mesh_for_job(test_mesh, setup_config.get("quad_meshes_folder"))
        print(f"Copying {test_mesh} into {job_folder}")
        destination_test_mesh = os.path.join(job_folder, os.path.basename(test_mesh))
        destination_test_mesh = destination_test_mesh.replace("\\","/")
        shutil.copy2(test_mesh, destination_test_mesh)
        
        target_stiffness = row["Flexural Stiffness (N/mm)"]
        
        # Create unique results directory for each job
        base_results_dir = setup_config["base_results_dir"]
        # base_results_dir = 'C:/Users/Ryan.Larson.ROCKWELLINC/github/prepomax-optimization/determineMaterialProperties/output'
        unique_results_dir = os.path.join(base_results_dir, job_name)
        unique_results_dir = unique_results_dir.replace(os.sep, "/")
        
        # Create the YAML parameters
        params = {'poisson': poisson,
                  'displacement': row["Displacement (mm)"],
                  'results_directory': unique_results_dir,  # Now unique per job
                  'ccx_executable': setup_config["ccx_executable"],
                  'disp_pmx_file': setup_config["disp_pmx_file"],
                  'geo_source_file': setup_config["geo_source_file"],
                  'geo_target_file': f'{destination_test_mesh}',
                  'target_stiffness': target_stiffness,
                  'log_file': f'{job_name}.log',
                  'job_name': job_name,
                  'opt_working_directory': setup_config["opt_working_directory"],
            }
        
        # # Create the YAML parameters
        # params = {'poisson': poisson,
        #           'displacement': row["Displacement (mm)"],
        #           'results_directory': unique_results_dir,  # Now unique per job
        #           'ccx_executable': 'C:/Users/Administrator/prepomax-optimization/determineMaterialProperties/PrePoMax v2.2.0/PrePoMax.com',
        #           'disp_pmx_file': 'C:/Users/Administrator/prepomax-optimization/determineMaterialProperties/pmx_files/v2/displacement_v2.pmx',
        #           'geo_source_file': 'C:/Users/Administrator/prepomax-optimization/determineMaterialProperties/pmx_files/v2/base_geometry.stl',
        #           'geo_target_file': f'C:/tmp/job/{os.path.basename(test_mesh)}',
        #           'target_stiffness': target_stiffness,
        #           'log_file': f'{job_name}.log',
        #           'job_name': job_name,
        #           'opt_working_directory': 'C:/Users/Administrator/prepomax-optimization/determineMaterialProperties/modules',
        #     }
        
        # Create the YAML file
        yaml_filename = f"{job_name}.yaml"
        yaml_filepath = os.path.join(job_folder, yaml_filename)
        with open(yaml_filepath, 'w') as file:
            yaml.dump(params, file, default_flow_style=False)
            
        df_test_data.loc[index, "Job Created"] = 1
        
    df_test_data.to_excel(test_data_filepath, index=False)
    print("\nALL PROCESSING COMPLETE")
        

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create FEA job folders from test data and scans.")
    parser.add_argument("--quad-remesh", choices=["auto", "manual"], default="auto",
                        help="auto (default): run Quad Remesher in Blender for each test mesh. "
                             "manual: pause so the meshes can be remeshed by hand.")
    parser.add_argument("--blender", default=None,
                        help=f"Override the 'blender_executable' path in {SETUP_CONFIG} for this run")
    args = parser.parse_args()
    
    poisson = 0.3
    
    create_jobs(poisson, quad_remesh=args.quad_remesh, blender_exe=args.blender)
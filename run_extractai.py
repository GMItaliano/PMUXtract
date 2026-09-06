import os
import yaml

from ExtractAI.extractai import feature_extraction
from ExtractAI.helper.configure import update_debug_flag_in_files

def organize_paths(config_paths, multiple_dirs=False):
    setup_config_paths = {}

    if multiple_dirs and isinstance(config_paths["wrk_dir"], list):
        wrk_dir_size = len(config_paths.get("wrk_dir", []))
        res_dir_size = len(config_paths.get("res_dir", []))
        root_dir = config_paths.get("root_dir", os.getcwd())

        if res_dir_size > wrk_dir_size:
            raise ValueError("Result directory path cannot be longer than working directory path.")
        for i in range(wrk_dir_size):
            curr_wrk_dir = config_paths["wrk_dir"][i]
            curr_wrk_dir_name = os.path.basename(curr_wrk_dir)
            possible_res_dir = os.path.join(root_dir, f"results/{curr_wrk_dir_name}_results")
            os.makedirs(possible_res_dir, exist_ok=True)
            curr_res_dir = config_paths["res_dir"][i] if i < res_dir_size else possible_res_dir

            setup_config_paths[curr_wrk_dir_name] = {"wrk_dir": curr_wrk_dir,
                                                    "root_dir": root_dir,
                                                    "res_dir": curr_res_dir}
        return setup_config_paths


def main():
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    yaml_config = "config.yaml"
    yaml_path = os.path.join(current_dir, yaml_config)

    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"Configuration file {yaml_config} not found in {current_dir}")
    
    with open(yaml_path, 'r') as file:
        config = yaml.safe_load(file)

        if "Paths" not in config:
            raise KeyError("Missing required section: 'Paths'")
        if "ExtractAI" not in config:
            raise KeyError("Missing required section: 'ExtractAI'")

        print("Initializing Feature Extraction")

        paths_config = organize_paths(config["Paths"], multiple_dirs=config.get("Framework", False)) 

        extract = feature_extraction()
        for dir_name, paths in paths_config.items() if config.get("Framework", False) else [("single_dir", config["Paths"])]:
            print(f"\nProcessing directory: {dir_name}")
            if config.get("DEBUG") is not None:
                debug_value = config["DEBUG"]
                update_debug_flag_in_files(os.path.join(current_dir, "ExtractAI"), debug_flag="DEBUG_FLAG", new_value=debug_value)
            extract.init_feat_extraction(paths, config["ExtractAI"])
            extract.fe_main()

if __name__ == "__main__":
    main()

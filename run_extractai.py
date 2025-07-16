import os
import yaml

from ExtractAI.extract import feature_extraction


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

        extract = feature_extraction()
        paths_flag = extract.init_feat_extraction(config["Paths"], config["ExtractAI"])
        extract.fe_main(paths_flag)
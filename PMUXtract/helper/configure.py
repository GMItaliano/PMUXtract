# Funtion that iterates over each file in the dir and check if a DEBUG_FLAG is present and changes it accordingly
import os
import re

def update_debug_flag_in_files(directory, debug_flag="debug_flag", new_value=True):
    """
    Iterate over each Python file in the given directory and update the debug_flag value.

    :param directory: Path to the directory containing Python files.
    :param debug_flag: The name of the debug flag variable to search for.
    :param new_value: The new value to set for the debug flag (True or False).
    """
    if not os.path.isdir(directory):
        raise ValueError(f"The provided path '{directory}' is not a valid directory.")
    
    # Regex pattern to match the debug flag assignment
    pattern = re.compile(rf'^{debug_flag}\s*=\s*(True|False)', re.MULTILINE)
    replacement = f"{debug_flag} = {new_value}"
    
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith('.py'):
                file_path = os.path.join(root, file)
                with open(file_path, 'r') as f:
                    content = f.read()
                
                # Check if the debug flag is present
                if pattern.search(content):
                    # Replace the debug flag value
                    new_content = pattern.sub(replacement, content)
                    with open(file_path, 'w') as f:
                        f.write(new_content)
                    print(f"Updated {debug_flag} in {file_path}")
                #else:
                   # print(f"No {debug_flag} found in {file_path}")
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # Loads values from the .env file if it exists

def setup_sumo():
    sumo_home = os.environ.get('SUMO_HOME')

    if not sumo_home:
        sys.exit(
            "Error: SUMO_HOME is not set.\n"
            "Set it in Windows Environment Variables OR in the .env file in the project root."
        )

    if not Path(sumo_home).exists():
        sys.exit(f"Error: The path '{sumo_home}' does not exist. Check SUMO_HOME.")

    tools = os.path.join(sumo_home, 'tools')
    sys.path.append(tools)
    return sumo_home
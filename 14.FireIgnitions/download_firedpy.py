import argparse
from pathlib import Path
from firedpy.data_classes import BurnData
from firedpy.utilities.logger import init_logger

def parse_args():
    parser = argparse.ArgumentParser(description="Download firedpy data")
    parser.add_argument("-p", "--project_directory", required=True, type=str)
    parser.add_argument("-c", "--country", default=None, type=str)
    parser.add_argument("-t", "--tiles", default=None, type=str, nargs='+')
    parser.add_argument("-sf", "--shape_file", default=None, type=str)
    parser.add_argument("-y1", "--start_year", default=2000, type=int)
    parser.add_argument("-y2", "--end_year", default=2025, type=int)
    return parser.parse_args()

def main():
    args = parse_args()
    proj_dir = Path(args.project_directory).expanduser().absolute()
    init_logger(project_directory=proj_dir)
    
    burn_data = BurnData(project_directory=proj_dir)
    burn_data.get_burns(
        country=args.country, 
        tiles=args.tiles, 
        shape_file=args.shape_file, 
        start_year=args.start_year, 
        end_year=args.end_year
    )

if __name__ == "__main__":
    main()

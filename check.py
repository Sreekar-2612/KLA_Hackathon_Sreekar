import json
import math
from pathlib import Path



def solve_cases(case : Dict,steps: int = 6) -> List[List[float]]:
    

def main(input_path : str = "data.json", output_path : str = "output.json") -> None:
    with open(input_path,"r",encoding="utf-8") as f:
        cases = json.load(f)


        results = [solve_case(cases) for case in cases]

        


if __name__ == "__main__":
    main()
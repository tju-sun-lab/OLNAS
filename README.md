# User Guide of the Operator-Level NAS


We propose the NAS search method to identify low-power operators.



## Requirements  
- python=3.9
- numpy
- pytorch 
- torchvision  
- operator_cuda

You can use Anaconda to manage environments. Create an environment with `conda create -n operator python=3.9`.

Activate the environment with `conda activate operator`.

Install numpy with `pip install numpy`.

Install PyTorch and torchvision with `pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu118`.

Navigate to the `operator_cuda` folder of this file and install operator_cuda with `pip install . --no-build-isolation`.

## Parameter Description
Below is an explanation of the parameters in the global.ini file.
- **pop_start_size = 10**  
  The number of individuals in the initial population at the start of the algorithm.

- **pop_max_size = 100**  
  The maximum number of individuals that the population is allowed to contain, used to limit population growth.

- **pop_select_size = 10**  
  The number of individuals randomly selected from the population for **NSGA-III** selection.

- **operation_number = 1, 2, 4, 5, 6, 7, 8, 9**  
  The set of selected operator indices (excluding multiplication operators).  
  The corresponding operators are defined as follows:  
  - `1`: ( a + b )  
  - `2`: ( a - b )  
  - `3`: ( sign(a) * b )  
  - `4`: ( min(a, b) )  
  - `5`: ( max(a, b) )  
  - `6`: ( sign(a) )  
  - `7`: ( |a| )  
  - `8`: ( a )  
  - `9`: ( -a )  
  - `10`: ( max(a, 0) )  
  - `11`: ( min(a, 0) )

- **available_gpu = (0, 1)**  
  The indices of the GPUs available for computation.

- **is_running = 0**  
  To continue the previous search, set it to 1. To start a new search from the beginning, set it to 0.
  
## Usage

Run evolve.py file directly to search the best operator on the CIFAR10 dataset. You will see the running log like:

```
> python evolve.py
2026-02-03 07:41:28,158 INFO    : *************************
2026-02-03 07:41:28,159 INFO    : Initialize...
2026-02-03 07:41:28,164 INFO    : EVOLVE[9-gen]-Begin to evaluate the fitness
2026-02-03 07:41:28,164 INFO    : Begin to generate python files
2026-02-03 07:41:28,227 INFO    : Finish the generation of python files
2026-02-03 07:41:28,227 INFO    : Query fitness from cache
2026-02-03 07:41:28,289 INFO    : Total hit 0 individuals for fitness
```

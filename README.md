Copyrights: Joohwan Seo & Seoyeon Choi.   
Please let us know if this is used for any publications.

## Environmental Setup

### config
Contains controller and train/eval configurations.

### custom_env
Defines the custom environment generated using robosuite. Currently available: 
``two_arm_handover`` and ``two_arm_peg_in_hole``.

Both are relatively simple.

### data_collection
Contains scripted policies to run custom environment, colleting raw dataset.

### utils
contains auxiliary functions for the evaluation and preprocessing etc

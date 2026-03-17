import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import pickle

real_force_file_names = ["cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_big_cut_on_left_bone1.pickle",
                         "cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_cut_a_lot_on_the_bone1.pickle",
                         "cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_large_cut_on_the_left2.pickle",
                         "cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_large_cut_on_the_right_bone3.pickle",
                         "cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_just_scratched_a_little_on_the_right.pickle",
                         "cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_just_scratch_the_right_bone2.pickle",
                         "cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_just_touch_a_little_bone.pickle",
                         "cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_knife_just_touch_a_little_bit_of_bone.pickle",
                         "cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_no_touching3.pickle",
                         "cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_not_touching_the_bone1.pickle",
                         "cutting_data_combined_core_base_with_mold_simplified_nominal_trajectory_seems_bone_is_not_cut.pickle"]

plt.figure(0)
plt.rcParams.update({'font.size': 12})
# for i in range(2):
#     with open(f'log/cutting_data_airdry_clay_pure_core{i + 1}.pickle', 'rb') as f:
#         data_list = pickle.load(f)

#     if i == 0:
#         label = 'airdry clay'
#     else:
#         label = None
#     plt.plot(data_list[:, 6], color = "gold", label = label)


# for i in range(3):
#     with open(f'logs/sim_cutting_data_multi_material_cut_bone{i + 1}.pickle', 'rb') as f:
#         force_recording = pickle.load(f)

#     if i == 0:
#         label = 'cut bone'
#     else:
#         label = None
#     plt.plot(force_recording[0], color = "tab:orange", label = label)

# for i in range(3):
#     with open(f'logs/sim_cutting_data_multi_material_cut_flesh{i + 1}.pickle', 'rb') as f:
#         force_recording = pickle.load(f)

#     if i == 0:
#         label = 'cut flesh'
#     else:
#         label = None
#     plt.plot(force_recording[0], color = "tab:blue", label = label)

for i in range(0, 4):
    with open(f'log/'+real_force_file_names[i], 'rb') as f:
        force_recording = pickle.load(f)
        if i == 0:
            plt.plot(force_recording[170:, 6], label="bone is cut", color="tab:blue")
        else:
            plt.plot(force_recording[170:, 6], color="tab:blue")

for i in range(4, 11):
    with open(f'log/'+real_force_file_names[i], 'rb') as f:
        force_recording = pickle.load(f)
        if i == 4:
            plt.plot(force_recording[170:, 6], label="bone not cut", color="tab:orange")
        else:
            plt.plot(force_recording[170:, 6], color="tab:orange")

plt.title("x")
plt.xlabel("timestep")
plt.ylabel("force/N")
plt.legend()
plt.savefig("./media/real_force_simple_nominal_trajectory_x.png")
plt.show()
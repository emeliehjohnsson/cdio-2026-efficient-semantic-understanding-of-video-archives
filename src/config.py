config =  \
{
    "database_path": "../../dataset/BBC/Videos",
    "dataset_fps": float(25),
    "tmp_dir_path": "./tmp",
    "json_database_path": "../DB/database.json",

    # Raw RGB pixel budget per batch, in decimal GB, after resizing large frames
    # to 256x256. At that size, 1 GB holds 5086 frames (256 * 256 * 3 bytes each).
    # Leave extra RAM for decoding an original frame, Pillow/Python and modules.
    "video_frame_ram_gb": 4.0,

    "query_message": "what would you like to search for today?\n",
    "num_candidates_coarse_search": 10,
    "seed": 67,
    "debug": True,
    "do_semantic_scene_segmentation": False,

    #SBD related settings
    "SBD":
        {
            "method": "pyscene", #Valid choices: naive, pyscenedetect
            "pyscene":
            {
                "threshold": 27,
                "min_scene_len": 25
            }
        }
}

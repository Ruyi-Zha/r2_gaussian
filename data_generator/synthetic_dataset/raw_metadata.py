raw_info = [
    {
        "raw_path": r"/root/r2_gaussian/data_generator/synthetic_dataset/20260412_lvpcb_16bit_3d_256x256x50.raw",
        "output_name": "2_10piston",
        "file_type": "raw",
        "dtype": "uint16",
        "shape": [256, 256, 50],
        "spacing": [1.0, 1.0, 1.0],
        # Keep the measured slab instead of padding its 50-layer direction
        # with zeros to form a 256^3 cube. The transpose below stores the
        # project volume as [raw_Z, raw_Y, raw_X] = [50, 256, 256].
        "reshape": None,
        "preserve_shape": True,
        "transpose": [2, 1, 0],
        "z_invert": False,
    },
]

"""Private timing and ordered parallel utility functions.

Adapted from VectorMapMerge (80897e6).
"""

from concurrent.futures import ThreadPoolExecutor
import logging
from multiprocessing import Pool
from time import perf_counter

from tqdm import tqdm


def get_logger():
    return logging.getLogger("csmapping.single_session")


class TicToc:
    def __init__(self):
        self.time_dict = {}

    def tic(self, key_name="tmp"):
        if key_name not in self.time_dict:
            self.time_dict[key_name] = {"time": 0, "number": 0, "t0": perf_counter()}
        else:
            self.time_dict[key_name]["t0"] = perf_counter()

    def toc(self, key_name="tmp"):
        if key_name not in self.time_dict:
            raise ValueError(f"No writer started for {key_name}")
        t1 = perf_counter()
        elapsed_time = (t1 - self.time_dict[key_name]["t0"]) * 1000
        self.time_dict[key_name]["time"] += elapsed_time
        self.time_dict[key_name]["number"] += 1
        return elapsed_time

    def print_summary(self, logger=None):
        sorted_time_dict = sorted(
            self.time_dict.items(), key=lambda x: x[1]["time"] / (x[1]["number"] + 1e-6)
        )
        for k, v in sorted_time_dict:
            if k == "tmp":
                continue
            average_time = v["time"] / v["number"] if v["number"] > 0 else 0
            if logger is not None:
                logger.debug(f"Average Time for {k}: {average_time:.2f} ms")
            else:
                print(f"Average Time for {k}: {average_time:.2f} ms")


class SummaryWriter(TicToc):
    def __init__(self):
        super().__init__()
        self.stats_dict = {}

    def write(self, *args):
        keys = args[0::2]
        values = args[1::2]
        for key, value in zip(keys, values):
            if key not in self.stats_dict:
                self.stats_dict[key] = {
                    "value": value,
                    "number": 0,
                    "min": value,
                    "max": value,
                }
            self.stats_dict[key]["value"] += value
            self.stats_dict[key]["number"] += 1
            self.stats_dict[key]["min"] = min(self.stats_dict[key]["min"], value)
            self.stats_dict[key]["max"] = max(self.stats_dict[key]["max"], value)

    def print_summary(self, logger=None):
        for k, v in self.stats_dict.items():
            average_value = v["value"] / v["number"] if v["number"] > 0 else 0
            min_value, max_value = v["min"], v["max"]
            if logger is not None:
                logger.debug(
                    f"{k}: {average_value:.2f} ({min_value:.2f}, {max_value:.2f})"
                )
            else:
                print(f"{k}: {average_value:.2f} ({min_value:.2f}, {max_value:.2f})")
        super().print_summary(logger)


def mt_wrapper(func, args_list, chunk_size=None, parallel_mtd="none", remove_none=True):
    if len(args_list) == 0:
        return []
    # split the args_list into chunks to avoid memory error and show progress bar
    if not isinstance(args_list[0], tuple):
        args_list = [(x,) for x in args_list]
    results = []
    # get the name of the function
    name = func.__name__ if hasattr(func, "__name__") else func.func.__name__
    # timer.tic(name)
    if parallel_mtd == "none" or parallel_mtd is False or parallel_mtd is None:
        for i in tqdm(
            range(0, len(args_list)), desc="Execute {}".format(name), leave=False
        ):
            results.append(func(*args_list[i]))
    elif "process" in parallel_mtd.lower() or parallel_mtd is True:
        num_cores = 1
        with Pool(num_cores) as pool:
            results.extend(pool.starmap(func, args_list, chunksize=chunk_size))
    elif "thread" in parallel_mtd.lower():
        if chunk_size is None:
            chunk_size = len(args_list)
        else:
            chunk_size = min(chunk_size, len(args_list))
        for i in tqdm(
            range(0, len(args_list), chunk_size),
            desc="Multi-thread {} {}".format(name, chunk_size),
            leave=False,
        ):
            with ThreadPoolExecutor(max_workers=1) as executor:
                futures = [
                    executor.submit(func, *args)
                    for args in args_list[i : i + chunk_size]
                ]
                results.extend([future.result() for future in futures])
    else:
        raise ValueError("parallel_mtd should be none, thread, or process")
    # time_cost = timer.toc(name)
    # logger.info(f"Time cost for {name}: {time_cost:.2f} ms", verbose=False)
    # original_num = len(results)
    if remove_none:
        results = [x for x in results if x is not None]
    # logger.info(
    #     "num of args: {}, num of original results: {}, num of final results: {}".format(
    #         len(args_list), original_num, len(results), verbose=False
    #     )
    # )
    return results


timer = TicToc()
writer = SummaryWriter()

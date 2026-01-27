from argparse import Namespace
import logging
import os
import traceback
import sys


def set_logging(args: Namespace, simple_print: bool = True):
    base_formatter = logging.Formatter("%(asctime)s   %(message)s", "%Y-%m-%d %H:%M:%S")
    logger = logging.getLogger("")
    logger.setLevel(logging.INFO)

    info_file_handler = logging.FileHandler(
        os.path.join(args.output_folder, "info.log")
    )
    info_file_handler.setLevel(logging.INFO)
    info_file_handler.setFormatter(base_formatter)
    logger.addHandler(info_file_handler)

    if simple_print:
        print_logger = logging.StreamHandler(sys.stdout)
        print_logger.setLevel(logging.DEBUG)
        print_logger.setFormatter(base_formatter)
        logger.addHandler(print_logger)

    def exception_handler(type_, value, tb):
        logger.info("\n" + "".join(traceback.format_exception(type, value, tb)))

    sys.excepthook = exception_handler
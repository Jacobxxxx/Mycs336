try:
    from importlib.metadata import version, PackageNotFoundError
    __version__ = version("cs336_basics")
except PackageNotFoundError:
    __version__ = "unknown" # 如果没安装，就给个默认值，别报错
import os
import sys
import json
import logging
from loguru import logger as _logger
from loguru._logger import Logger
from regex import P


class LoggingSettings:
    """
    日志配置文件
    """
    loguru_json: bool = False
    """
    是否json格式输出
    """
    loguru_level: str = 'INFO'
    """
    默认日志等级 - INFO
    """
    loguru_stdout: bool = True
    """
    是否标准流输出（控制台打印）
    """
    log_file_enabled: bool = True
    """
    是否启用日志
    """
    log_file_base_dir: str = 'logs'
    """
    默认根路径
    """
    loguru_rotation: str = '50MB'
    loguru_retention: str = '30 days'
    loguru_compression: str = 'zip'
    

class InterceptHandler(logging.Handler):
    """
    logging.Handler是 Python 官方日志系统的“处理器”
    所有发送到 logging的日志，最终都会经过一个 Handler
    做一个新的日志接收器，专门用来接管 logging 的输出
    """


    # emit是 logging.Handler规定必须实现的方法，每当有日志产生时，logging 就会自动调用这个方法
    def emit(self, record: logging.LogRecord) -> None:
        """
        拦截标准 logging 记录并转发到 Loguru

        :param record: 原生 logging 日志记录
        :return: None
        """
        try:
            level = _logger.level(record.levelname).name # 将原生logging日志级别转换为loguru的日志级别(映射)
        except ValueError:
            level = record.levelno

        """
        这一段是为了让日志显示正确的文件名和行号。
        如果不写这段：使用logger打印日志的时候
            logger.info("hello")
        日志里可能显示：
            >>> interceptor.py:12 | hello
        但实际上应该是：
            >>> main.py:8 | hello
        -------------------------------------------
        logging.currentframe()→ 拿到当前函数调用的“调用栈”
        不断往回找（f_back），直到跳出 logging内部代码
        depth告诉 loguru：“真正的代码在第几层”
        """
        frame, depth = logging.currentframe(), 2 #
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        """
        _logger.opt(...) --> 开启 loguru 的高级选项
        depth=depth --> 修正代码行号
        exception=record.exc_info --> 如果有异常（try/except），把 traceback 打出来
        .log(level, ...) --> 用动态级别发送日志
        record.getMessage() --> 原始日志内容
        """
        _logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


class LoggerInitializer:
    """
    定义 logger 初始化器
    """

    def __init__(self):
        self._ensure_log_directory_exists()
        
    def _ensure_log_directory_exists(self):
        """
        确保日志目录存在

        :return: None
        """
        if not LoggingSettings.log_file_enabled:
            return
        if LoggingSettings.log_file_base_dir and not os.path.exists(LoggingSettings.log_file_base_dir):
            os.makedirs(LoggingSettings.log_file_base_dir, exist_ok=True)
    
    
    def init_(self):
        """
        初始化 logger

        :return: None
        """

        _logger.remove() # 删除默认日志处理器，不然会重复输出

        if LoggingSettings.loguru_stdout: # 如果是标准流输出(打印在控制台)
            if LoggingSettings.loguru_json: # 如果使用json格式输出
                _logger.add(
                    self._stdout_sink_json,
                    level=LoggingSettings.loguru_level,
                    enqueue=True,
                    filter=self._filter)
            else:
                _logger.add(
                    sys.stdout,
                    level=LoggingSettings.loguru_level,
                    enqueue=True,
                    filter=self._filter,
                    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | {message}"
                )
        if LoggingSettings.log_file_enabled: # 如果是文件输出
            info_log_path = os.path.join(LoggingSettings.log_file_base_dir, '{time:YYYY}', '{time:MM}', '{time:DD}', 'info.log')
            error_log_path = os.path.join(LoggingSettings.log_file_base_dir, '{time:YYYY}', '{time:MM}', '{time:DD}', 'error.log')
            _logger.add(
                info_log_path,
                level='INFO',
                rotation=LoggingSettings.loguru_rotation,
                retention=LoggingSettings.loguru_retention,
                compression=LoggingSettings.loguru_compression,
                enqueue=True,
                filter=self._info_file_filter,
                serialize=LoggingSettings.loguru_json,
            )
            _logger.add(
                error_log_path,
                level='WARNING',
                rotation=LoggingSettings.loguru_rotation,
                retention=LoggingSettings.loguru_retention,
                compression=LoggingSettings.loguru_compression,
                enqueue=True,
                filter=self._error_file_filter,
                serialize=LoggingSettings.loguru_json,
            )


        return _logger

    def _stdout_sink_json(self, message):
        """
        将 Loguru 日志记录序列化为 JSON 并输出到 stdout

        :param message: Loguru 消息对象
        :return: None
        """

        record = message.record
        exception = None

        payload = {
            "time": record["time"].strftime("%Y-%m-%d %H:%M:%S"),
            "level": record["level"].name,
            "message": record["message"],
            "module": record["module"],
            "line": record["line"]
        }
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _filter(self, record: dict) -> bool:
        """
        注入 Trace 上下文并控制启动阶段日志输出

        :param record: Loguru 日志记录字典
        :return: 是否允许输出日志
        """
        if record['extra'].get('startup_phase'): # 是否启动时打印
            return bool(record['extra'].get('startup_log_enabled'))
        return True

    def _info_file_filter(self, record: dict) -> bool:
        """
        仅输出 INFO 级别日志到 info 文件

        :param record: Loguru 日志记录字典
        :return: 是否允许输出日志
        """
        return self._filter(record) and record['level'].name == 'INFO'

    def _error_file_filter(self, record: dict) -> bool:
        """
        输出 WARNING 及以上日志到 error 文件

        :param record: Loguru 日志记录字典
        :return: 是否允许输出日志
        """
        return self._filter(record) and record['level'].no >= logging.WARNING


log_initializer = LoggerInitializer()
iLogger = log_initializer.init_()

class NOVOException(Exception):
    def __init__(self, msg: str = "") -> None:
        super().__init__(msg)
        self.msg = msg

    def throw_yourself(self):
        raise NOVOException(self.msg)

class InvalidArgumentException(NOVOException):
    def __init__(self, msg: str) -> None:
        super().__init__(msg)


class DataInconsistencyException(NOVOException):
    def __init__(self, msg: str) -> None:
        super().__init__(msg)


class FunctionNotImplementedException(NOVOException):
    def __init__(self, msg: str) -> None:
        super().__init__(msg)

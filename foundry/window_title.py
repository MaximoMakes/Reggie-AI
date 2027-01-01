"""Use the Chat title in the original Windows shell, whose compiled title predates the two views."""
from pathlib import Path
import os

def chat_title(root):
    if os.name!='nt' or os.getenv('FOUNDRY_SUPERVISED')!='1' or os.getenv('REGGIE_VIEW')!='chat':return None
    import ctypes as api
    from ctypes import wintypes as w
    import psutil
    # A Windows virtual environment adds one Python launcher between the server and its shell.
    try:
        parent=psutil.Process().parent()
        if parent and parent.name().lower() in ('python.exe','pythonw.exe'):parent=parent.parent()
        if not parent or Path(parent.exe()).resolve()!=(root/'Reggie Foundry.exe').resolve():return None
        threads=parent.threads()
    except (psutil.Error,OSError):return None
    user=api.WinDLL('user32',use_last_error=True)
    callback=api.WINFUNCTYPE(w.BOOL,w.HWND,w.LPARAM)
    user.EnumThreadWindows.argtypes=[w.DWORD,callback,w.LPARAM]
    user.EnumThreadWindows.restype=w.BOOL
    user.GetWindowThreadProcessId.argtypes=[w.HWND,api.POINTER(w.DWORD)]
    user.GetWindowThreadProcessId.restype=w.DWORD
    user.GetWindowTextW.argtypes=[w.HWND,w.LPWSTR,api.c_int]
    user.GetWindowTextW.restype=api.c_int
    user.SetWindowTextW.argtypes=[w.HWND,w.LPCWSTR]
    user.SetWindowTextW.restype=w.BOOL
    done=[]
    @callback
    def check_window(hwnd,_):
        pid=w.DWORD()
        user.GetWindowThreadProcessId(hwnd,api.byref(pid))
        if pid.value!=parent.pid:return True
        title=api.create_unicode_buffer(128)
        user.GetWindowTextW(hwnd,title,len(title))
        if title.value=='Reggie Foundry':
            user.SetWindowTextW(hwnd,'Reggie Chat')
            user.GetWindowTextW(hwnd,title,len(title))
        if title.value=='Reggie Chat':
            done.append(title.value)
            return False
        return True
    for thread in threads:
        user.EnumThreadWindows(thread.id,check_window,0)
        if done:return done[0]
    return None

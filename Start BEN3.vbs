' Starts BEN3 as a desktop window with no console.
' Closing the window (X or Alt+F4) unloads the model and frees all VRAM.
' Output and errors go to ben3.log in this folder.
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
here = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = here
sh.Run """" & here & "\.venv\Scripts\pythonw.exe"" """ & here & "\app.py""", 0, False

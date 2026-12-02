' Starts BEN3 in your web browser (http://127.0.0.1:7860) with no console.
' Closing the browser tab does NOT stop it: use Quit in the app to unload the model and exit.
' Running this again while BEN3 is open just opens another tab.
' Output and errors go to ben3.log in this folder.
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
here = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = here
sh.Run """" & here & "\.venv\Scripts\pythonw.exe"" """ & here & "\app.py"" --browser", 0, False

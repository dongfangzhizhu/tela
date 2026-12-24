$ErrorActionPreference = "Stop"
$out = "C:\AI_Models\minimaxnative\workbench_data\model_setup\task_register_result.txt"
try {
    $taskName = "MinimaxNative_ModelSetup_1900"
    $python = "C:\Users\Administrator\miniconda3\python.exe"
    $script = "D:\AI\convert\minimaxnative\tools\scheduled_model_setup.py"
    $arg = '"' + $script + '" --scheduled'
    $action = New-ScheduledTaskAction -Execute $python -Argument $arg -WorkingDirectory "D:\AI\convert\minimaxnative"
    $trigger = New-ScheduledTaskTrigger -Daily -At 19:00
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Description "Tela Studio: download all RTX 4090 usable models at 19:00 daily, backup+replace old models, then verify and run GPU smoke tests" -Force | Out-Null
    $t = Get-ScheduledTask -TaskName $taskName
    $info = Get-ScheduledTaskInfo -TaskName $taskName
    $lines = @(
        "OK",
        "TaskName=" + $t.TaskName,
        "State=" + $t.State,
        "Execute=" + $t.Actions[0].Execute,
        "Arguments=" + $t.Actions[0].Arguments,
        "WorkingDirectory=" + $t.Actions[0].WorkingDirectory,
        "TriggerStart=" + $t.Triggers[0].StartBoundary,
        "NextRunTime=" + $info.NextRunTime,
        "ExecutionTimeLimit=" + $t.Settings.ExecutionTimeLimit,
        "LogonType=" + $t.Principal.LogonType,
        "RunLevel=" + $t.Principal.RunLevel
    )
    Set-Content -Path $out -Value $lines -Encoding UTF8
} catch {
    Set-Content -Path $out -Value @("ERR", $_.Exception.Message) -Encoding UTF8
}

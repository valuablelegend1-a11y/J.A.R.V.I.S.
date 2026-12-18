import psutil

battery = psutil.sensors_battery()
percent = battery.percent


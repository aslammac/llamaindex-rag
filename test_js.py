from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
import time

opts = Options()
opts.add_argument('--headless')
opts.set_capability('goog:loggingPrefs', {'browser': 'ALL'})
driver = webdriver.Chrome(options=opts)
driver.get("http://localhost:8000")
time.sleep(2)
driver.execute_script("document.getElementById('query-input').value = 'hello';")
driver.execute_script("document.getElementById('send-btn').click();")
time.sleep(1)
for entry in driver.get_log('browser'):
    print(entry['level'], entry['message'])
driver.quit()

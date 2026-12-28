#!/bin/bash
sudo apt install python3-pip
sudo apt install python3-venv
python3 -m venv marlenv
source marlenv/bin/activate

pip install wheel setuptools pip --upgrade
pip3 install wheel setuptools pip --upgrade

pip install -r requirements.txt

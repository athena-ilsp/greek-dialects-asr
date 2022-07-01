import os
import glob
import librosa
import argparse
import re
from num2words import num2words

# num2words(1985, lang='pk')
# num2words(1762, lang='pk')
# num2words(1762, lang='tr')
# num2words(1762, lang='en')
# num2words(1762, lang='es')

MONTHS = {
    1: 'Ocák',
    2: 'Šubát',
    3: 'Mart',
    4: 'Nisán',
    5: 'Májs',
    6: 'Hazyrán',
    7: 'Temmýz',
    8: 'Agustós',
    9: 'Ejlǘl',
    10: 'Ekím',
    11: 'Kásym',
    12: 'Aralýk',
}


# https://github.com/jfilter/clean-text
# https://www.geeksforgeeks.org/normalizing-textual-data-with-python/
# https://alvinntnu.github.io/python-notes/nlp/text-normalization-eng.html
# https://stackoverflow.com/questions/10993612/how-to-remove-xa0-from-string-in-python
# https://stackoverflow.com/questions/33051147/normalize-different-date-data-into-single-format-in-python
# https://stackoverflow.com/questions/18737863/passing-a-function-to-re-sub-in-python
# https://stackoverflow.com/questions/12597370/python-replace-string-pattern-with-output-of-function
# https://flexiple.com/python/python-regex-replace/
# https://appdividend.com/2022/01/27/python-regex-replace/
# https://stackoverflow.com/questions/4289331/how-to-extract-numbers-from-a-string-in-python
# https://www.tutorialspoint.com/How-to-extract-date-from-text-using-Python-regular-expression
# https://stackoverflow.com/questions/71499365/how-to-extract-date-in-month-d-yr-format-using-regex
# https://stackoverflow.com/questions/4289331/how-to-extract-numbers-from-a-string-in-python/4289415#4289415


# Function to translate dates to text
def date2words(match,delimiter):
    print(match)
    date = match
    date_parts = date.split(delimiter)
    day = num2words(int(date_parts[0]), lang='pk')
    month = MONTHS[int(date_parts[1])]
    year = num2words(int(date_parts[2]), lang='pk')
    print(day+" "+month+" "+year)
    return day+" "+month+" "+year



# /data/scratch/kosmas/filotis_studio_rec/R_31_n5WzHj.txt #  2003te,
# /data/scratch/kosmas/filotis_studio_rec/R_02_9G75fk.txt # 12-05-2010

# Date example: 12-05-2010 (R_02)
# R_31_n5WzHj.txt : Jíme so mi je Sebaidín, na 42 godíny som i ažónen som ad 2003te.

# Load txt as one line string
txt_path = '/data/scratch/kosmas/filotis_studio_rec/R_02_9G75fk.txt'
with open(txt_path, 'r') as file:
    txt_data = file.read().replace('\n', '')

# Find and replace all dates in format DD-MM-YYYY
delimiter = "-"
r = re.compile(r'\d{2}-\d{2}-\d{4}')
all_dates = re.findall(r,txt_data)
for d in all_dates:
    new_txt = txt_data.replace(d, date2words(d,delimiter))

# Find and replace all dates in format DD/MM/YYYY
delimiter = "/"
r = re.compile(r'\d{2}/\d{2}/\d{4}')
all_dates = re.findall(r,txt_data)
for d in all_dates:
    new_txt = txt_data.replace(d, date2words(d,delimiter))

# Find and replace all numbers
rr = re.findall("[-+]?[.]?[\d]+(?:,\d\d\d)*[\.]?\d*(?:[eE][-+]?\d+)?", new_txt)
# for n in rr:


# r.sub(partial(date2words, delimiter), txt_data)

def my_replace(match):
    print(match)
    match = match.group()
    print(match)
    # return match + str(match.index('e'))
    return num2words(int(match), lang='pk')

# string = "The quick @red fox jumps over the @lame brown dog."
# re.sub(r'@\w+', my_replace, string)

re.sub("[-+]?[.]?[\d]+(?:,\d\d\d)*[\.]?\d*(?:[eE][-+]?\d+)?", my_replace, new_txt)


# Covert to lowercase
new_txt = new_txt.lower()


chars_to_ignore_regex = '[\,\?\.\!\-\;\:\"\“\%\‘\”\�]'

def remove_special_characters(batch):
    batch["sentence"] = re.sub(chars_to_ignore_regex, '', batch["sentence"]).lower() + " "
    return batch

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script to normalize pomak text')
    parser.add_argument('--txt_path', '-p', help='Path to text transcription files', type=str, required=True)
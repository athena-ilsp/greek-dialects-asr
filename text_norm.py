import os
import glob
import librosa
import argparse
import re
from num2words import num2words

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

MONTHS = {
    1: 'Ianuários',
    2: 'Fevruários',
    3: 'Márta',
    4: 'Aprílios',
    5: 'Májs',
    6: 'Iúnios',
    7: 'Iúlios',
    8: 'Ávgustos',
    9: 'Septémvrios',
    10: 'Októvrios',
    11: 'Kásym',
    12: 'Dekémvrios',
}

# Function to translate dates to text
def date2words(match,delimiter):
    # print(match)
    date = match
    date_parts = date.split(delimiter)
    day = num2words(int(date_parts[0]), lang='pk')
    month = MONTHS[int(date_parts[1])]
    year = num2words(int(date_parts[2]), lang='pk')
    # print(day+" "+month+" "+year)
    return day+" "+month+" "+year

def replace_num(match):
    # print(match)
    match = match.group()
    # print(match)
    return num2words(int(match), lang='pk')


# /data/scratch/kosmas/filotis_studio_rec/R_31_n5WzHj.txt # 2003te,
# /data/scratch/kosmas/filotis_studio_rec/R_02_9G75fk.txt # 12-05-2010

# Date example: 12-05-2010 (R_02)
# R_31_n5WzHj.txt : Jíme so mi je Sebaidín, na 42 godíny som i ažónen som ad 2003te.

def normalize_txt(txt_path):

    # Load txt as one line string
    # txt_path = '/data/scratch/kosmas/filotis_studio_rec/R_02_9G75fk.txt'

    with open(txt_path, 'r') as file:
        # txt_data = file.read().replace('\n', '')
        txt_data = file.read().replace('\n', ' ')
    
    print("\nOriginal:\n",txt_data)

    new_txt = txt_data

    # Find and replace all dates in format DD-MM-YYYY
    delimiter = "-"
    r = re.compile(r'\d{2}-\d{2}-\d{4}')
    all_dates = re.findall(r,new_txt)
    for d in all_dates:
        new_txt = new_txt.replace(d, date2words(d,delimiter))

    # Find and replace all dates in format DD/MM/YYYY
    delimiter = "/"
    r = re.compile(r'\d{2}/\d{2}/\d{4}')
    all_dates = re.findall(r,new_txt)
    
    for d in all_dates:
        new_txt = new_txt.replace(d, date2words(d,delimiter))

    # Find and replace all numbers
    # new_txt = re.sub("[-+]?[.]?[\d]+(?:,\d\d\d)*[\.]?\d*(?:[eE][-+]?\d+)?", replace_num, new_txt)
    new_txt = re.sub(r'\d+', replace_num, new_txt)
    # Ignore special characters
    chars_to_ignore_regex = '[\,\?\.\!\-\;\:\"\“\%\‘\”\�\•]'
    new_txt = re.sub(chars_to_ignore_regex,'', new_txt)

    # Covert to lowercase and remove any remaining leading and trailing white spaces.
    new_txt = new_txt.lower().lstrip().rstrip()

    # Remove multiple spaces, 
    # e.g. 'The     quick brown    fox' -> 'The quick brown fox'
    new_txt = re.sub(' +', ' ',new_txt)

    return new_txt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script to normalize pomak text')
    parser.add_argument('--txt_path', '-p', help='Path to text transcription files', type=str, required=True)
    
    args = parser.parse_args()

    result = normalize_txt(args.txt_path)
    print("\nResult:\n",result)

    # test
    t_path = '/data/scratch/kosmas/filotis_studio_rec/R_02_9G75fk.txt'
    t_path = '/data/scratch/kosmas/filotis_studio_rec/R_11_xoVY9q.txt'
    normalize_txt(t_path)

"""
Text normalization for Pomak
"""

import argparse
import re

from num2words import num2words

MONTHS = {
    1: "Ianuários",
    2: "Fevruários",
    3: "Márta",
    4: "Aprílios",
    5: "Májs",
    6: "Iúnios",
    7: "Iúlios",
    8: "Ávgustos",
    9: "Septémvrios",
    10: "Októvrios",
    11: "Kásym",
    12: "Dekémvrios",
}


def date2words(sentence, return_separator=False):
    """
    regular expression that matches a date in the following formats:
    dd-mm-yyyy, dd-mm-yy, dd/mm/yyyy, dd/mm/yy. Single digits for day and month are also captured.
    @sentence: a sentence string, e.g.: "When? On 21/05/11, 21-09-1991, 12/05/2010 or 12-4-33?"
    @return_separator: Whether to return the separator ("/", "-") or to simply leave a space
    """
    # if there is a match, it returns tuples of the seperator together with the date, e.g.:
    # [('21', '/', '05', '/', '11'), ('21', '-', '09', '-', '1991'),
    # ('12', '/', '05', '/', '2010'), ('12', '-', '4', '-', '33')]
    match = re.findall(
        r"(\d{1}(?:\d{1})?)(\-|\/)(\d{1}(?:\d{1})?)(\-|\/)(\d{2}(?:\d{2})?)", sentence
    )
    if match:
        for date in match:
            # for each match, replace the month digit with its literal
            day = num2words(int(date[0]), lang="pk")
            month = MONTHS[int(date[2])]
            year = num2words(int(date[4]), lang="pk")
            separator = date[1] if return_separator else " "
            sentence = sentence.replace(
                f"{''.join(date)}", f"{day}{separator}{month}{separator}{year}"
            )
    return sentence


def replace_num(match):
    """
    Receives a regex digit match and replaces that digit with its pomak literal
    """
    match = match.group()
    return num2words(int(match), lang="pk")


# you may want to replace pomak characters that don't exist in current models,
# for instance: {"ņ": "n", "ü": "u", "ǘ": "u"}
CHARS = {}


def replace_chars(sentence):
    """
    replaces certain accented characters (from dict CHARS) in a string
    @sentence: sentence string
    """
    res = ""
    for character in sentence:
        new = CHARS[character] if character in CHARS else character
        res += new

    return res


def normalize_txt(
    txt_path, replace_characters=False, do_lowercase=True, encoding="utf-8-sig"
):
    """
    Load txt as one line string and normalize it
    @txt_path: path to text file, e.g., '/data/scratch/kosmas/filotis_studio_rec/R_02_9G75fk.txt'
    """

    with open(txt_path, "r", encoding=encoding) as file:
        txt_data = file.read().replace("\n", " ")
    return normalize_string(
        txt_str=txt_data,
        replace_characters=replace_characters,
        do_lowercase=do_lowercase,
    )


def normalize_string(txt_str, replace_characters, do_lowercase):
    """
    Normalize a pomak string by:
    - replacing dates with their literal
    - replacing numbers with their literal
    - removing special characters
    - lowering the text
    - striping trailing white space
    @txt_str: a text string
    @replace_characters: whether to replace specific characters (specified in the CHARS dict)
    @do_lowercase: whether to lowercase all words
    """
    # Find and replace all dates
    new_txt = date2words(txt_str)

    # Find and replace all numbers
    new_txt = re.sub(r"\d+", replace_num, new_txt)

    # Ignore special characters
    chars_to_ignore = "[\[\,\?\.\!\-\;\:\/\"\“\„\%\”\�\–'\`\«\»\(\)\—\’\…\³'̌\•\]]"
    new_txt = re.sub(chars_to_ignore, " ", new_txt)

    if replace_characters:
        new_txt = replace_chars(new_txt)

    if do_lowercase:
        # don't lowercase when aligning text and audio, for instance
        new_txt = new_txt.lower()

    # Remove any remaining leading and trailing white spaces.
    new_txt = new_txt.lstrip().rstrip()

    # Remove multiple spaces,
    # e.g. 'The     quick brown    fox' -> 'The quick brown fox'
    new_txt = re.sub(" +", " ", new_txt)

    return new_txt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script to normalize pomak text")
    parser.add_argument(
        "--txt_path",
        "-p",
        help="Path to text transcription file",
        type=str,
        required=True,
    )
    args = parser.parse_args()

    result = normalize_txt(args.txt_path)
    print("\nResult:\n", result)

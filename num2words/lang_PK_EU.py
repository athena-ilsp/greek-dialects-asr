# -*- coding: utf-8 -*-
# Copyright (c) 2003, Taro Ogawa.  All Rights Reserved.
# Copyright (c) 2013, Savoir-faire Linux inc.  All Rights Reserved.
# Copyright (c) 2017, Tufan Kaynak, Framras.  All Rights Reserved.

# This library is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation; either
# version 2.1 of the License, or (at your option) any later version.
# This library is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# Lesser General Public License for more details.
# You should have received a copy of the GNU Lesser General Public
# License along with this library; if not, write to the Free Software
# Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
# MA 02110-1301 USA

from __future__ import unicode_literals

from .base import Num2Word_Base


class Num2Word_PK(Num2Word_Base):
    def __init__(self):
        self.precision = 2
        self.negword = "eksi"
        self.pointword = "virgül"
        self.CURRENCY_UNIT = "lira"
        self.CURRENCY_SUBUNIT = "kuruş"
        self.errmsg_nonnum = "Sadece sayılar yazıya çevrilebilir."
        self.errmsg_floatord = "Tam sayı olmayan {} sıralamada kullanılamaz."
        self.errmsg_negord = "Pozitif olmayan {} sıralamada kullanılamaz."
        self.errmsg_toobig = (
            "abs({}) sayı yazıya çevirmek için çok büyük. "
            "Yazıya çevrilebilecek en büyük rakam {}."
        )
        self.exclude_title = []
        self.DECIMAL_SIGN = ","
        self.ORDINAL_SIGN = "."
        self.ZERO = "sýfyr"
        self.CARDINAL_ONES = {
            "1": "bir",
            "2": "ikí",
            "3": "üč",
            "4": "dørt",
            "5": "beš",
            "6": "altý",
            "7": "jedí",
            "8": "sekís",
            "9": "dokús",
        }
        self.ORDINAL_ONES = {
            "1": "birinci",
            "2": "ikinci",
            "3": "üçüncü",
            "4": "dördüncü",
            "5": "beşinci",
            "6": "altıncı",
            "7": "yedinci",
            "8": "sekizinci",
            "9": "dokuzuncu",
        }
        self.CARDINAL_TENS = {
            "1": "on",
            "2": "jirmí",
            "3": "otús",
            "4": "kyrk",
            "5": "ellí",
            "6": "altmýš",
            "7": "jetmíš",
            "8": "seksén",
            "9": "doksán",
        }
        self.ORDINAL_TENS = {
            "1": "onuncu",
            "2": "yirminci",
            "3": "otuzuncu",
            "4": "kırkıncı",
            "5": "ellinci",
            "6": "altmışıncı",
            "7": "yetmişinci",
            "8": "sekseninci",
            "9": "doksanıncı",
        }
        self.HUNDREDS = {
            "2": "ikí",
            "3": "üč",
            "4": "dørt",
            "5": "beš",
            "6": "altý",
            "7": "jedí",
            "8": "sekís",
            "9": "dokús",
        }
        self.CARDINAL_HUNDRED = ("jus",)
        self.ORDINAL_HUNDRED = ("yüzüncü",)
        self.CARDINAL_TRIPLETS = {
            1: "bin",
            2: "miljón",
            3: "miljár",
            4: "trilyon",
            5: "katrilyon",
            6: "kentilyon",
        }
        self.ORDINAL_TRIPLETS = {
            1: "bininci",
            2: "milyonuncu",
            3: "milyarıncı",
            4: "trilyonuncu",
            5: "katrilyonuncu",
            6: "kentilyon",
        }
        self.MAXVAL = (10 ** ((len(self.CARDINAL_TRIPLETS) + 1) * 3)) - 1

        self.integers_to_read = []
        self.total_triplets_to_read = 0
        self.total_digits_outside_triplets = 0
        self.order_of_last_zero_digit = 0

    def to_cardinal(self, value):
        wrd = ""
        is_cardinal = self.verify_cardinal(value)
        if not is_cardinal:
            return wrd

        if not int(value) == value:
            return self.to_cardinal_float(value)
        self.to_splitnum(value)

        if self.order_of_last_zero_digit >= len(self.integers_to_read[0]):
            # number like 00 and all 0s and even more, raise error
            return wrd

        if self.total_triplets_to_read == 1:
            if self.total_digits_outside_triplets == 2:
                if self.order_of_last_zero_digit == 1:
                    # number like x0, read cardinal x0 and return
                    wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][0], "")
                    print(229)
                    return wrd
                if self.order_of_last_zero_digit == 0:
                    # number like xy, read cardinal xy and return
                    print(f"145 {wrd}")
                    wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][0], "")
                    print(f"149 {wrd}")
                    wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][1], "")
                print(f"153 {wrd}")
                return wrd

            if self.total_digits_outside_triplets == 1:
                if self.order_of_last_zero_digit == 0:
                    # number like x, read cardinal x and return
                    wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][0], "")
                    if self.integers_to_read[0][0] == "0":
                        return self.ZERO
                    print(250)
                    return wrd

            if self.total_digits_outside_triplets == 0:
                if self.order_of_last_zero_digit == 2:
                    # number like x00, read cardinal x00 and return
                    print(f"{wrd} 184")

                    wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                    print(f"{wrd} 187")
                    if wrd:
                        # otherwise it leaves an empty space at the beginning of the string
                        wrd = f"{wrd} {self.CARDINAL_HUNDRED[0]}"
                    else:
                        wrd = self.CARDINAL_HUNDRED[0]
                    print(f"{wrd} 260")
                    return wrd
                if self.order_of_last_zero_digit == 1:
                    # number like xy0, read cardinal xy0 and return
                    wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                    wrd += self.CARDINAL_HUNDRED[0]
                    wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][1], "")
                    print(271)
                    return wrd
                if self.order_of_last_zero_digit == 0:
                    # number like xyz, read cardinal xyz and return
                    wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                    wrd = f"{wrd} {self.CARDINAL_HUNDRED[0]}"
                    wrd = f"{wrd} {self.CARDINAL_TENS.get(self.integers_to_read[0][1], '')}"
                    print(f"201 {wrd}")
                    # no space between the two final digits
                    wrd = f"{wrd}{self.CARDINAL_ONES.get(self.integers_to_read[0][2], '')}"
                    print(f"204 {wrd}")
                    return wrd

        if self.total_triplets_to_read >= 2:
            if self.total_digits_outside_triplets == 2:
                if self.order_of_last_zero_digit == len(self.integers_to_read[0]) - 1:
                    # number like x0 and all 0s, read cardinal x0 0..0
                    #  and return
                    wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][0], "")
                    wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                    print(300)
                    return wrd
                if self.order_of_last_zero_digit == len(self.integers_to_read[0]) - 2:
                    # number like xy and all 0s, read cardinal xy 0..0
                    #  and return
                    wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][0], "")
                    wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][1], "")
                    wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                    print(f"234 {wrd}")
                    return wrd
                if self.order_of_last_zero_digit < len(self.integers_to_read[0]) - 2:
                    # number like xy and others, read cardinal xy n..n
                    #  and return
                    wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][0], "")
                    wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][1], "")
                    wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                    print(f"262 {wrd}")

            if self.total_digits_outside_triplets == 1:
                if self.order_of_last_zero_digit == len(self.integers_to_read[0]) - 1:
                    # number like x and all 0s, read cardinal x 0..0
                    #  and return
                    if not (
                        self.total_triplets_to_read == 2
                        and self.integers_to_read[0][0] == "1"
                    ):
                        wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][0], "")
                    wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                    print(f"344, {wrd}")
                    return wrd
                if self.order_of_last_zero_digit < len(self.integers_to_read[0]) - 1:
                    # number like x and others, read cardinal x n..n
                    #  and return
                    if not (
                        self.total_triplets_to_read == 2
                        and self.integers_to_read[0][0] == "1"
                    ):
                        print(f"285 {wrd}")
                        wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][0], "")
                    print(f"288 {wrd}")
                    wrd = f"{wrd}{' ' if wrd else ''}{self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]}"

                    print(f"290 {wrd}")

            if self.total_digits_outside_triplets == 0:
                if self.order_of_last_zero_digit == len(self.integers_to_read[0]) - 1:
                    # number like x00 and all 0s, read cardinal x00 0..0
                    #  and return
                    wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                    wrd += self.CARDINAL_HUNDRED[0]
                    wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                    print(f"369, {wrd}")
                    return wrd
                if self.order_of_last_zero_digit == len(self.integers_to_read[0]) - 2:
                    # number like xy0 and all 0s, read cardinal xy0 0..0
                    #  and return
                    wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                    wrd += self.CARDINAL_HUNDRED[0]
                    wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][1], "")
                    wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                    print(f"385, {wrd}")
                    return wrd
                if self.order_of_last_zero_digit == len(self.integers_to_read[0]) - 3:
                    # number like xyz and all 0s, read cardinal xyz 0..0
                    #  and return
                    wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                    wrd += self.CARDINAL_HUNDRED[0]
                    wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][1], "")
                    wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][2], "")
                    wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                    print(f"402, {wrd}")
                    return wrd
                if self.order_of_last_zero_digit < len(self.integers_to_read[0]) - 3:
                    # number like xyz and all others, read cardinal xyz n..n
                    wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                    wrd += self.CARDINAL_HUNDRED[0]
                    wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][1], "")
                    if not (
                        self.total_triplets_to_read == 2
                        and self.integers_to_read[0][2] == "1"
                    ):
                        wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][2], "")
                    print(f"349 {wrd}")
                    wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]

            for i in list(range(self.total_triplets_to_read - 1, 0, -1)):
                reading_triplet_order = self.total_triplets_to_read - i
                if self.total_digits_outside_triplets == 0:
                    last_read_digit_order = reading_triplet_order * 3
                else:
                    last_read_digit_order = (
                        reading_triplet_order - 1
                    ) * 3 + self.total_digits_outside_triplets

                if (
                    not self.integers_to_read[0][
                        last_read_digit_order : last_read_digit_order + 3
                    ]
                    == "000"
                ):
                    if not self.integers_to_read[0][last_read_digit_order] == "0":
                        print(f"363 {wrd}")
                        wrd = f"{wrd} {self.HUNDREDS.get(self.integers_to_read[0][last_read_digit_order], '')}"
                        print(f"366 {wrd}")
                        if (
                            self.order_of_last_zero_digit
                            == len(self.integers_to_read[0])
                            - (last_read_digit_order)
                            - 1
                        ):
                            if i == 1:
                                wrd += self.CARDINAL_HUNDRED[0]
                                print(f"443, {wrd}")
                                return wrd
                            elif i > 1:
                                wrd += self.CARDINAL_HUNDRED[0]
                                wrd += self.CARDINAL_TRIPLETS[i - 1]
                                print(f"447, {wrd}")
                                return wrd
                        else:
                            print(f"449, {wrd}")
                            wrd = f"{wrd} {self.CARDINAL_HUNDRED[0]} "

                    if not self.integers_to_read[0][last_read_digit_order + 1] == "0":
                        if (
                            self.order_of_last_zero_digit
                            == len(self.integers_to_read[0])
                            - (last_read_digit_order)
                            - 2
                        ):
                            if i == 1:
                                wrd += self.CARDINAL_TENS.get(
                                    self.integers_to_read[0][last_read_digit_order + 1],
                                    "",
                                )
                                print(f"460, {wrd}")
                                return wrd
                            elif i > 1:
                                wrd += self.CARDINAL_TENS.get(
                                    self.integers_to_read[0][last_read_digit_order + 1],
                                    "",
                                )
                                print(f"471, {wrd}")
                                wrd += self.CARDINAL_TRIPLETS[i - 1]
                                print(f"468, {wrd}")
                                return wrd
                        else:
                            wrd += self.CARDINAL_TENS.get(
                                self.integers_to_read[0][last_read_digit_order + 1], ""
                            )
                            print(f"480, {wrd}")

                    if not self.integers_to_read[0][last_read_digit_order + 2] == "0":
                        if (
                            self.order_of_last_zero_digit
                            == len(self.integers_to_read[0])
                            - (last_read_digit_order)
                            - 3
                        ):
                            if i == 1:
                                wrd += self.CARDINAL_ONES.get(
                                    self.integers_to_read[0][last_read_digit_order + 2],
                                    "",
                                )
                                print(f"485, {wrd}")
                                return wrd
                            if i == 2:
                                if (
                                    not self.integers_to_read[0][
                                        last_read_digit_order : last_read_digit_order
                                        + 2
                                    ]
                                    == "00"
                                ):
                                    wrd += self.CARDINAL_ONES.get(
                                        self.integers_to_read[0][
                                            last_read_digit_order + 2
                                        ],
                                        "",
                                    )
                                elif (
                                    not self.integers_to_read[0][
                                        last_read_digit_order + 2
                                    ]
                                    == "1"
                                ):
                                    wrd += self.CARDINAL_ONES.get(
                                        self.integers_to_read[0][
                                            last_read_digit_order + 2
                                        ],
                                        "",
                                    )
                                wrd += self.CARDINAL_TRIPLETS[i - 1]
                                print(f"503, {wrd}")
                                return wrd
                            if i > 2:
                                wrd += self.CARDINAL_ONES.get(
                                    self.integers_to_read[0][last_read_digit_order + 2],
                                    "",
                                )
                                wrd += self.CARDINAL_TRIPLETS[i - 1]
                                print(f"511, {wrd}")
                                return wrd
                        else:
                            if (
                                not self.integers_to_read[0][
                                    last_read_digit_order : last_read_digit_order + 2
                                ]
                                == "00"
                            ):
                                wrd += self.CARDINAL_ONES.get(
                                    self.integers_to_read[0][last_read_digit_order + 2],
                                    "",
                                )
                            else:
                                if i == 2:
                                    if (
                                        not self.integers_to_read[0][
                                            last_read_digit_order : last_read_digit_order
                                            + 2
                                        ]
                                        == "00"
                                    ):
                                        wrd += self.CARDINAL_ONES.get(
                                            self.integers_to_read[0][
                                                last_read_digit_order + 2
                                            ],
                                            "",
                                        )
                                    elif (
                                        not self.integers_to_read[0][
                                            last_read_digit_order + 2
                                        ]
                                        == "1"
                                    ):
                                        wrd += self.CARDINAL_ONES.get(
                                            self.integers_to_read[0][
                                                last_read_digit_order + 2
                                            ],
                                            "",
                                        )
                    print(f"539, {wrd}")
                    wrd += self.CARDINAL_TRIPLETS[i - 1]

        return wrd

    def to_cardinal_float(self, value):
        self.to_splitnum(value)
        wrd = ""
        wrd += self.pointword
        if len(self.integers_to_read[1]) >= 1:
            wrd += self.CARDINAL_TENS.get(self.integers_to_read[1][0], "")
            print(f"480 {wrd}")
        if len(self.integers_to_read[1]) == 2:
            wrd += self.CARDINAL_ONES.get(self.integers_to_read[1][1], "")

        if self.integers_to_read[0] == "0":
            wrd = self.ZERO + wrd
        else:
            wrd = self.to_cardinal(int(self.integers_to_read[0])) + wrd
        return wrd

    def verify_cardinal(self, value):
        iscardinal = True
        try:
            if not float(value) == value:
                iscardinal = False
        except (ValueError, TypeError):
            raise TypeError(self.errmsg_nonnum)
        if abs(value) >= self.MAXVAL:
            raise OverflowError(self.errmsg_toobig.format(value, self.MAXVAL))
        return iscardinal

    def verify_ordinal(self, value):
        isordinal = True
        try:
            if not int(value) == value:
                isordinal = False
            if not abs(value) == value:
                raise TypeError(self.errmsg_negord.format(value))
        except (ValueError, TypeError):
            raise TypeError(self.errmsg_nonnum)
        if abs(value) >= self.MAXVAL:
            raise OverflowError(self.errmsg_toobig.format(value, self.MAXVAL))
        return isordinal

    def to_ordinal(self, value):
        wrd = ""
        isordinal = self.verify_ordinal(value)
        if isordinal:
            self.to_splitnum(value)

            if self.order_of_last_zero_digit >= len(self.integers_to_read[0]):
                # number like 00 and all 0s and even more, raise error
                return wrd

            if self.total_triplets_to_read == 1:
                if self.total_digits_outside_triplets == 2:
                    if self.order_of_last_zero_digit == 1:
                        # number like x0, read ordinal x0 and return
                        wrd += self.ORDINAL_TENS.get(self.integers_to_read[0][0], "")
                        return wrd
                    if self.order_of_last_zero_digit == 0:
                        # number like xy, read ordinal xy and return
                        wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][0], "")
                        print(f"537 {wrd}")
                        wrd += self.ORDINAL_ONES.get(self.integers_to_read[0][1], "")
                        return wrd

                if self.total_digits_outside_triplets == 1:
                    if self.order_of_last_zero_digit == 0:
                        # number like x, read ordinal x and return
                        wrd += self.ORDINAL_ONES.get(self.integers_to_read[0][0], "")
                        if self.integers_to_read[0][0] == "0":
                            return "sıfırıncı"
                        return wrd

                if self.total_digits_outside_triplets == 0:
                    if self.order_of_last_zero_digit == 2:
                        # number like x00, read ordinal x00 and return
                        wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                        wrd += self.ORDINAL_HUNDRED[0]
                        return wrd
                    if self.order_of_last_zero_digit == 1:
                        # number like xy0, read ordinal xy0 and return
                        wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                        wrd += self.CARDINAL_HUNDRED[0]
                        wrd += self.ORDINAL_TENS.get(self.integers_to_read[0][1], "")
                        return wrd
                    if self.order_of_last_zero_digit == 0:
                        # number like xyz, read ordinal xyz and return
                        wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                        wrd += self.CARDINAL_HUNDRED[0]
                        wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][1], "")
                        print(f"580 {wrd}")
                        if not self.integers_to_read[0][2] == "0":
                            wrd += self.ORDINAL_ONES.get(
                                self.integers_to_read[0][2], ""
                            )
                        return wrd

            if self.total_triplets_to_read >= 2:
                if self.total_digits_outside_triplets == 2:
                    if (
                        self.order_of_last_zero_digit
                        == len(self.integers_to_read[0]) - 1
                    ):
                        # number like x0 and all 0s, read ordinal x0 0..0
                        #  and return
                        wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][0], "")
                        wrd += self.ORDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                        print(f"599 {wrd}")
                        return wrd
                    if (
                        self.order_of_last_zero_digit
                        == len(self.integers_to_read[0]) - 2
                    ):
                        # number like xy and all 0s, read ordinal xy 0..0
                        #  and return
                        wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][0], "")
                        print(f"608 {wrd}")
                        wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][1], "")
                        wrd += self.ORDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                        return wrd
                    if (
                        self.order_of_last_zero_digit
                        < len(self.integers_to_read[0]) - 2
                    ):
                        # number like xy and others, read cardinal xy n..n
                        #  and return
                        wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][0], "")
                        print(f"623 {wrd}")
                        wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][1], "")
                        wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]

                if self.total_digits_outside_triplets == 1:
                    if (
                        self.order_of_last_zero_digit
                        == len(self.integers_to_read[0]) - 1
                    ):
                        # number like x and all 0s, read ordinal x 0..0
                        #  and return
                        if not (
                            self.total_triplets_to_read == 2
                            and self.integers_to_read[0][0] == "1"
                        ):
                            wrd += self.CARDINAL_ONES.get(
                                self.integers_to_read[0][0], ""
                            )
                        wrd += self.ORDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                        return wrd
                    if (
                        self.order_of_last_zero_digit
                        < len(self.integers_to_read[0]) - 1
                    ):
                        # number like x and others, read cardinal x n..n
                        #  and return
                        if not (
                            self.total_triplets_to_read == 2
                            and self.integers_to_read[0][0] == "1"
                        ):
                            wrd += self.CARDINAL_ONES.get(
                                self.integers_to_read[0][0], ""
                            )
                        wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]

                if self.total_digits_outside_triplets == 0:
                    if (
                        self.order_of_last_zero_digit
                        == len(self.integers_to_read[0]) - 1
                    ):
                        # number like x00 and all 0s, read ordinal x00 0..0
                        #  and return
                        wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                        wrd += self.CARDINAL_HUNDRED[0]
                        wrd += self.ORDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                        return wrd
                    if (
                        self.order_of_last_zero_digit
                        == len(self.integers_to_read[0]) - 2
                    ):
                        # number like xy0 and all 0s, read ordinal xy0 0..0
                        #  and return
                        wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                        wrd += self.CARDINAL_HUNDRED[0]
                        wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][1], "")
                        wrd += self.ORDINAL_TRIPLETS[self.total_triplets_to_read - 1]
                        print(f"685 {wrd}")
                        return wrd
                    if (
                        self.order_of_last_zero_digit
                        == len(self.integers_to_read[0]) - 3
                    ):
                        # number like xyz and all 0s, read ordinal xyz 0..0
                        #  and return
                        wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                        wrd += self.CARDINAL_HUNDRED[0]
                        wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][1], "")
                        print(f"698 {wrd}")
                        wrd += self.CARDINAL_ONES.get(self.integers_to_read[0][2], "")
                        wrd += self.ORDINAL_TRIPLETS[self.total_triplets_to_read - 1]

                        return wrd
                    if (
                        self.order_of_last_zero_digit
                        < len(self.integers_to_read[0]) - 3
                    ):
                        # number like xyz and all others, read cardinal
                        #  xyz n..n
                        wrd += self.HUNDREDS.get(self.integers_to_read[0][0], "")
                        wrd += self.CARDINAL_HUNDRED[0]
                        wrd += self.CARDINAL_TENS.get(self.integers_to_read[0][1], "")
                        print(f"718 {wrd}")
                        if not (
                            self.total_triplets_to_read == 2
                            and self.integers_to_read[0][2] == "1"
                        ):
                            wrd += self.CARDINAL_ONES.get(
                                self.integers_to_read[0][2], ""
                            )
                        wrd += self.CARDINAL_TRIPLETS[self.total_triplets_to_read - 1]

                for i in list(range(self.total_triplets_to_read - 1, 0, -1)):
                    reading_triplet_order = self.total_triplets_to_read - i
                    if self.total_digits_outside_triplets == 0:
                        last_read_digit_order = reading_triplet_order * 3
                    else:
                        last_read_digit_order = (
                            reading_triplet_order - 1
                        ) * 3 + self.total_digits_outside_triplets

                    if (
                        not self.integers_to_read[0][
                            last_read_digit_order : last_read_digit_order + 3
                        ]
                        == "000"
                    ):
                        if not self.integers_to_read[0][last_read_digit_order] == "0":
                            if (
                                not self.integers_to_read[0][last_read_digit_order]
                                == "1"
                            ):
                                wrd += self.CARDINAL_ONES.get(
                                    self.integers_to_read[0][last_read_digit_order], ""
                                )
                            if (
                                self.order_of_last_zero_digit
                                == len(self.integers_to_read[0])
                                - (last_read_digit_order)
                                - 1
                            ):
                                if i == 1:
                                    wrd += self.ORDINAL_HUNDRED[0]
                                    return wrd
                                elif i > 1:
                                    wrd += self.CARDINAL_HUNDRED[0]
                                    wrd += self.ORDINAL_TRIPLETS[i - 1]
                                    return wrd
                            else:
                                wrd += self.CARDINAL_HUNDRED[0]

                        if (
                            not self.integers_to_read[0][last_read_digit_order + 1]
                            == "0"
                        ):
                            if (
                                self.order_of_last_zero_digit
                                == len(self.integers_to_read[0])
                                - (last_read_digit_order)
                                - 2
                            ):
                                if i == 1:
                                    wrd += self.ORDINAL_TENS.get(
                                        self.integers_to_read[0][
                                            last_read_digit_order + 1
                                        ],
                                        "",
                                    )
                                    return wrd
                                elif i > 1:
                                    wrd += self.CARDINAL_TENS.get(
                                        self.integers_to_read[0][
                                            last_read_digit_order + 1
                                        ],
                                        "",
                                    )
                                    print(f"781 {wrd}")
                                    wrd += self.ORDINAL_TRIPLETS[i - 1]
                                    return wrd
                            else:
                                wrd += self.CARDINAL_TENS.get(
                                    self.integers_to_read[0][last_read_digit_order + 1],
                                    "",
                                )
                                print(f"789 {wrd}")

                        if (
                            not self.integers_to_read[0][last_read_digit_order + 2]
                            == "0"
                        ):
                            if (
                                self.order_of_last_zero_digit
                                == len(self.integers_to_read[0])
                                - (last_read_digit_order)
                                - 3
                            ):
                                if i == 1:
                                    wrd += self.ORDINAL_ONES.get(
                                        self.integers_to_read[0][
                                            last_read_digit_order + 2
                                        ],
                                        "",
                                    )
                                    return wrd
                                if i == 2:
                                    if (
                                        not self.integers_to_read[0][
                                            last_read_digit_order : last_read_digit_order
                                            + 2
                                        ]
                                        == "00"
                                    ):
                                        wrd += self.CARDINAL_ONES.get(
                                            self.integers_to_read[0][
                                                last_read_digit_order + 2
                                            ],
                                            "",
                                        )
                                    elif (
                                        not self.integers_to_read[0][
                                            last_read_digit_order + 2
                                        ]
                                        == "1"
                                    ):
                                        wrd += self.CARDINAL_ONES.get(
                                            self.integers_to_read[0][
                                                last_read_digit_order + 2
                                            ],
                                            "",
                                        )
                                    wrd += self.ORDINAL_TRIPLETS[i - 1]
                                    return wrd
                                if i > 2:
                                    wrd += self.CARDINAL_ONES.get(
                                        self.integers_to_read[0][
                                            last_read_digit_order + 2
                                        ],
                                        "",
                                    )
                                    wrd += self.ORDINAL_TRIPLETS[i - 1]
                                    return wrd
                            else:
                                if (
                                    not self.integers_to_read[0][
                                        last_read_digit_order : last_read_digit_order
                                        + 2
                                    ]
                                    == "00"
                                ):
                                    wrd += self.CARDINAL_ONES.get(
                                        self.integers_to_read[0][
                                            last_read_digit_order + 2
                                        ],
                                        "",
                                    )
                                else:
                                    if (
                                        not self.integers_to_read[0][
                                            last_read_digit_order : last_read_digit_order
                                            + 2
                                        ]
                                        == "00"
                                    ):
                                        wrd += self.CARDINAL_ONES.get(
                                            self.integers_to_read[0][
                                                last_read_digit_order + 2
                                            ],
                                            "",
                                        )
                                    elif (
                                        not self.integers_to_read[0][
                                            last_read_digit_order + 2
                                        ]
                                        == "1"
                                    ):
                                        wrd += self.CARDINAL_ONES.get(
                                            self.integers_to_read[0][
                                                last_read_digit_order + 2
                                            ],
                                            "",
                                        )

                        wrd += self.CARDINAL_TRIPLETS[i - 1]

        return wrd

    def to_splitnum(self, val):
        float_digits = str(int(val * 10 ** self.precision))
        if not int(val) == 0:
            self.integers_to_read = [
                str(int(val)),
                float_digits[len(float_digits) - self.precision :],
            ]
        else:
            self.integers_to_read = [
                "0",
                "0" * (self.precision - len(float_digits))
                + float_digits[len(float_digits) - self.precision :],
            ]
        if len(self.integers_to_read[0]) % 3 > 0:
            self.total_triplets_to_read = (len(self.integers_to_read[0]) // 3) + 1
        elif len(self.integers_to_read[0]) % 3 == 0:
            self.total_triplets_to_read = len(self.integers_to_read[0]) // 3
        self.total_digits_outside_triplets = len(self.integers_to_read[0]) % 3

        okunacak = list(self.integers_to_read[0][::-1])
        self.order_of_last_zero_digit = 0
        found = 0
        for i in range(len(okunacak) - 1):
            if int(okunacak[i]) == 0 and found == 0:
                self.order_of_last_zero_digit = i + 1
            else:
                found = 1

    def to_currency(self, value):
        if int(value) == 0:
            return "bedelsiz"
        valueparts = self.to_cardinal(value).split(self.pointword)
        if len(valueparts) == 1:
            return valueparts[0] + self.CURRENCY_UNIT
        if len(valueparts) == 2:
            return self.CURRENCY_UNIT.join(valueparts) + self.CURRENCY_SUBUNIT

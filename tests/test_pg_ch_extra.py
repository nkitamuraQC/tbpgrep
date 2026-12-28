import importlib
import re

from pointgroup.pglib import point_group


def test_import():
    importlib.import_module('pointgroup.pglib.pg_ch_extra')


def test_num():
    assert len(point_group) == 32


def test_character_rows_satisfy_orthogonality():
    for pg, character_table in point_group.items():
        class_names = list(character_table)
        class_sizes = []
        for class_name in class_names:
            match = re.match(r'\d+', class_name)
            class_sizes.append(int(match.group()) if match else 1)
        irrep_count = len(character_table['E'])
        group_order = sum(class_sizes)

        assert all(
            len(characters) == irrep_count
            for characters in character_table.values()
        ), f"{pg}: character rows have inconsistent lengths"

        rows = [
            [character_table[class_name][irrep] for class_name in class_names]
            for irrep in range(irrep_count)
        ]
        for i, row in enumerate(rows):
            for j, other_row in enumerate(rows):
                inner_product = sum(
                    size * character * other_character
                    for size, character, other_character
                    in zip(class_sizes, row, other_row)
                )
                if i == j:
                    # Complex-conjugate irreps are combined into real-valued rows.
                    assert inner_product in (group_order, 2 * group_order), (
                        f"{pg}: irrep {i} has invalid norm {inner_product}"
                    )
                else:
                    assert inner_product == 0, (
                        f"{pg}: irreps {i} and {j} are not orthogonal "
                        f"(inner product {inner_product})"
                    )


from ia.training.record import _int_tuple


def test_int_tuple_parses_comma_separated_ints():
    assert _int_tuple("0,0,1280,720") == (0, 0, 1280, 720)
    assert _int_tuple("0,1,3,2") == (0, 1, 3, 2)

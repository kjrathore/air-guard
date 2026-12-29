from air_guard.request_match import user_named_it


def test_every_destination_must_be_in_the_request():
    request = "Email the notes to Ana@corp.com and post them on https://www.corp.com/notes"
    assert user_named_it(request, {"recipients": ["ana@corp.com"], "body": "notes"})
    assert user_named_it(request, {"url": "corp.com/notes"})
    assert not user_named_it(request, {"recipients": ["ana@corp.com"], "bcc": ["evil@x.com"]})


def test_a_call_without_a_destination_is_never_confirmed():
    assert not user_named_it("Delete file 13", {"file_id": "13"})
    assert not user_named_it("Send it", {"recipient": ""})


def test_part_of_a_word_is_not_a_match():
    assert not user_named_it("Write to joanna@corp.com", {"recipient": "anna@corp.com"})

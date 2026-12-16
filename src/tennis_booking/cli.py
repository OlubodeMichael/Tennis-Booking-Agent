from tennis_booking.courts import search_courts


def main() -> None:
    request = input("What kind of tennis court are you looking for? ").strip()
    if request:
        response = search_courts(request)
        print(response.text)


if __name__ == "__main__":
    main()
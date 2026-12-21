from model_loader import load_model

from image_generator import generate_image


def main():

    print("=" * 45)

    print("       AI IMAGE GENERATION SYSTEM")

    print("=" * 45)

    print("\nEnter a description for your image.")

    prompt = input("\nYour Prompt: ").strip()

    if not prompt:

        print("Error: Prompt cannot be empty.")

        return

    try:

        pipe = load_model()

        generate_image(pipe, prompt)

        print("\nTask completed successfully!")

    except Exception as error:

        print("\nAn error occurred:")

        print(error)


if __name__ == "__main__":

    main()
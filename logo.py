from PIL import Image, ImageDraw, ImageFont

# Create an image with white background
width, height = 800, 800
background_color = (255, 255, 255)
image = Image.new("RGB", (width, height), background_color)
draw = ImageDraw.Draw(image)

# Define text and font
title = "Tolerance"
subtitle1 = "Honesty"
subtitle2 = "Commitment"

# Load a font
font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
title_font = ImageFont.truetype(font_path, 60)
subtitle_font = ImageFont.truetype(font_path, 40)

# Define colors
title_color = (0, 0, 255)
subtitle_color = (0, 128, 0)

# Calculate text size and position
title_width, title_height = draw.textsize(title, font=title_font)
subtitle1_width, subtitle1_height = draw.textsize(subtitle1, font=subtitle_font)
subtitle2_width, subtitle2_height = draw.textsize(subtitle2, font=subtitle_font)

# Position the text in the center
title_position = ((width - title_width) / 2, (height - title_height) / 3)
subtitle1_position = ((width - subtitle1_width) / 2, (height - subtitle1_height) / 1.8)
subtitle2_position = ((width - subtitle2_width) / 2, (height - subtitle2_height) / 1.4)

# Draw the text on the image
draw.text(title_position, title, fill=title_color, font=title_font)
draw.text(subtitle1_position, subtitle1, fill=subtitle_color, font=subtitle_font)
draw.text(subtitle2_position, subtitle2, fill=subtitle_color, font=subtitle_font)

# Draw an icon representing psychology (a simple brain icon)
icon_color = (255, 0, 0)
icon_position = (width // 2 - 100, height // 6 - 100)
icon_size = (200, 200)
draw.ellipse([icon_position, (icon_position[0] + icon_size[0], icon_position[1] + icon_size[1])], outline=icon_color, width=5)

# Save the image
image_path = "logo_psychology.png"
image.save(image_path)

image.show()  # Display the image for confirmation
image_path

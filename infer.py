"""
This code a slight modification of perplexity by hugging face
https://huggingface.co/docs/transformers/perplexity

Both this code and the orignal code are published under the MIT license.

by Burhan Ul tayyab and Nicholas Chua
"""

from model import GPT2PPL

# initialize the model
model = GPT2PPL()

sentence = "Communities throughout New England have been attempting to regulate short-term rentals since sites like Airbnb took off in the 2010s. Now, with record-high home prices and historically low inventory, there is an increased urgency in such regulation,particularly among those who worry that developers will come in and buy up swaths of housing to flip for a fortune on the short-term rental market.In New Hampshire, where the rental vacancy rate has dropped below 1 percent,housing advocates fear unchecked short-term rentals will put further pressure on an already strained market. The State Legislature recently voted against a bill that would have made it illegal for towns to create legislation restricting short-term rentals.We are at a crisis level on the supply of rental housing, said Nick Taylor, executive director of the Workforce Housing Coalition of the Greater Seacoast. Without enough affordable housing in southern New Hampshire towns, employers are having a hard time attracting employees, and workers are having a hard time finding a place to live, Taylor said."

#sentence = "On a crisp autumn morning, Sarah stepped out of her cozy apartment, the golden leaves crunching beneath her boots. The air was filled with the scent of freshly brewed coffee from the nearby café, mingling with the earthy aroma of fallen leaves. She wrapped her scarf tighter around her neck, feeling the chill of the early morning breeze.As she walked down the familiar streets of her neighborhood, she couldn’t help but admire the vibrant colors of the trees lining the sidewalks. The sun peeked through the branches, casting a warm glow over everything it touched. Sarah felt a sense of peace and contentment as she made her way to the local park.Upon arriving at the park, she found a quiet bench near the pond, where ducks were lazily swimming about. She sat down and took a deep breath, letting the tranquility of the surroundings wash over her. The sound of children laughing in the distance added to the serene atmosphere."

model(sentence)
